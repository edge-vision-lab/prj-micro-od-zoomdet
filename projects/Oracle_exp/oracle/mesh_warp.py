"""
oracle/mesh_warp.py

上書きを使わずに、物体を「確実に目標倍率」で拡大し、背景をなめらかに縮める変形（メッシュ方式）。

考え方:
  - 配置（どのクラスタをどこへ何倍で置くか）は layout.compute_oracle_layout で決めたものを使う。
  - 出力画像の画素ごと（stride=1 の既定）にノードを置き、各ノードの「元画像のどこを見るか」
    （逆写像）を求める。これは参考コード deform_laplacian.py と同じ、出力側から逆変換する作り。
  - 固定するノード（値を先に決めてしまうノード）:
      * 画像の外周                  → 恒等（動かさない）
      * 拡大したクラスタの dst の中 → src への相似変換（目標倍率どおり）
      * 保護対象（中・大物体、ignored 領域、拡大しない小物体）の中 → 恒等
  - それ以外のノード（背景）は、ラプラス方程式「各ノードの値 = 上下左右 4 つの平均」を満たすように
    連立方程式で決める。→ 拡大した物体の周りの背景が、消えるのではなくなめらかに押し縮められる。
  - 最後に、dst と保護対象の画素は解析的な値（相似変換・恒等）で上書きする
    （stride=1 ではノードの値と同じなので変わらない。stride>1 のときの補間誤差を消すため）。

連立方程式の解き方:
  - "direct": 直接法（LU 分解）。ノード数が少ない（stride>1）ときに速いが、
              画素ごと（約300万ノード）だとメモリを大量に使う（7GB では足りなかった）。
  - "amg"   : 代数的マルチグリッド法（pyamg）。画素ごとでも 2000x1500 で約25秒・約2GB。
              tol=1e-8 で直接法との差は約 0.0001px。
  - "auto"  : 未知数が 30 万を超えたら amg、それ以下は direct。

注意:
  - 背景のノードは調和補間なので、固定ノードがきつく詰まるとメッシュが裏返る
    （ヤコビアンの行列式が 0 以下になる）ことがある。count_foldovers で数える。

動作確認: プロジェクトの直下で  python -m oracle.mesh_warp

前回からの変更点:
  - oracle_mesh_warp.py を oracle/mesh_warp.py に移した（関数の中身は同じ。import 先だけ変更）
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import cv2

from oracle.transform import (box_pixel_range, cluster_factors, identity_map,
                              is_changed, paint_similarity)

# この未知数の数を超えたら、auto のときマルチグリッド法を使う
AMG_THRESHOLD = 300_000


# ---------------------------------------------------------------------------
# メッシュとラプラシアン
# ---------------------------------------------------------------------------
def make_node_coords(n_pixels, stride):
    """1 軸ぶんのノード位置（画素の添字）。0 から stride 間隔で、最後の画素も必ず含める。"""
    coords = np.arange(0, n_pixels - 1, stride, dtype=np.float64)
    return np.append(coords, n_pixels - 1)


def assemble_laplacian_matrix(grid_shape):
    """
    4 近傍のグラフラプラシアン（参考コードの同名関数をベクトル化したもの。中身は同じ）。
    行 i は「4 * (ノード i の値) - (上下左右の値の和)」を表す（外周のノードは隣の数だけ）。
    参考コードは lil_matrix に 1 要素ずつ足していたが、ノード数が多いと遅いので
    辺のリストからまとめて作るようにした。
    """
    n, m = grid_shape
    idx = np.arange(n * m).reshape(n, m)
    # 横方向の辺と縦方向の辺
    e1 = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
    e2 = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
    ones = np.ones(len(e1))
    adj = sp.coo_matrix((ones, (e1, e2)), shape=(n * m, n * m))
    adj = (adj + adj.T).tocsr()
    deg = np.asarray(adj.sum(axis=1)).ravel()
    return (sp.diags(deg) - adj).tocsr()


def nodes_in_box(xs, ys, box):
    """画素中心 (x + 0.5, y + 0.5) が box に入るノードの bool マスク (N, M)。"""
    x0, y0, x1, y1 = box
    in_x = (xs + 0.5 >= x0) & (xs + 0.5 < x1)
    in_y = (ys + 0.5 >= y0) & (ys + 0.5 < y1)
    return in_y[:, None] & in_x[None, :]


def node_constraints(xs, ys, clusters, identity_boxes):
    """
    固定ノードのマスクと、その目標値（元画像の参照座標、remap の画素中心の約束）を作る。

    xs, ys        : ノードの x 座標 (M,)、y 座標 (N,)
    clusters      : 配置済みのクラスタ（変形のあるものだけ相似変換で固定）
    identity_boxes: 恒等で固定する領域（保護対象と拡大しない小物体）
    戻り値: (fixed (N, M) bool, tx (N, M), ty (N, M))
    """
    gx, gy = np.meshgrid(xs, ys)
    fixed = np.zeros(gx.shape, dtype=bool)
    tx, ty = gx.copy(), gy.copy()   # 恒等が初期値

    # 外周は恒等で固定
    fixed[0, :] = fixed[-1, :] = fixed[:, 0] = fixed[:, -1] = True

    # 保護対象は恒等で固定（tx, ty は初期値のまま）
    for box in identity_boxes:
        fixed |= nodes_in_box(xs, ys, box)

    # 拡大したクラスタの dst は src への相似変換で固定
    for c in clusters:
        if not is_changed(c):
            continue
        mask = nodes_in_box(xs, ys, c["dst"])
        kx, ky = cluster_factors(c)
        sx0, sy0 = c["src"][0], c["src"][1]
        dx0, dy0 = c["dst"][0], c["dst"][1]
        tx[mask] = sx0 + (gx[mask] + 0.5 - dx0) / kx - 0.5
        ty[mask] = sy0 + (gy[mask] + 0.5 - dy0) / ky - 0.5
        fixed |= mask
    return fixed, tx, ty


def solve_linear_system(l_uu, rhs_list, solver, tol):
    """
    L_UU v = rhs を、右辺の数だけ（x と y）解く。行列の準備（分解）は 1 回だけ行う。
    solver: "direct"（LU 分解）/ "amg"（代数的マルチグリッド法）/ "auto"
    """
    if solver == "auto":
        solver = "amg" if l_uu.shape[0] > AMG_THRESHOLD else "direct"
    if solver == "direct":
        lu = splu(l_uu.tocsc())
        return [lu.solve(b) for b in rhs_list]
    import pyamg   # 画素ごとのメッシュのときだけ必要なので、ここで読み込む
    ml = pyamg.smoothed_aggregation_solver(l_uu.tocsr(), symmetry="symmetric")
    return [ml.solve(b, tol=tol, accel="cg") for b in rhs_list]


def solve_free_nodes(fixed, tx, ty, solver="auto", tol=1e-8):
    """
    固定されていないノードの値を、ラプラス方程式 L_UU v = -L_UK t_K で求める。
    （参考コード calculate_deformation と同じ連立方程式。等間隔メッシュなので右辺の delta は 0）
    """
    n, m = fixed.shape
    lap = assemble_laplacian_matrix((n, m))
    f = fixed.ravel()
    u_idx, k_idx = np.where(~f)[0], np.where(f)[0]
    qx, qy = tx.ravel().copy(), ty.ravel().copy()
    if len(u_idx) == 0:
        return qx.reshape(n, m), qy.reshape(n, m)

    l_uu = lap[u_idx][:, u_idx]
    l_uk = lap[u_idx][:, k_idx]
    vx, vy = solve_linear_system(l_uu, [-(l_uk @ qx[k_idx]), -(l_uk @ qy[k_idx])], solver, tol)
    qx[u_idx], qy[u_idx] = vx, vy
    return qx.reshape(n, m), qy.reshape(n, m)


def count_foldovers(xs, ys, qx, qy):
    """メッシュのセルごとにヤコビアンの行列式を求め、0 以下（裏返り）のセル数を返す。"""
    dx = np.diff(xs)[None, :]
    dy = np.diff(ys)[:, None]
    # 各セルの左上ノードでの前進差分
    a = (qx[:-1, 1:] - qx[:-1, :-1]) / dx   # ∂qx/∂x
    b = (qx[1:, :-1] - qx[:-1, :-1]) / dy   # ∂qx/∂y
    c = (qy[:-1, 1:] - qy[:-1, :-1]) / dx   # ∂qy/∂x
    d = (qy[1:, :-1] - qy[:-1, :-1]) / dy   # ∂qy/∂y
    return int(np.sum(a * d - b * c <= 0))


# ---------------------------------------------------------------------------
# ノードの値を画素ごとの逆写像に広げる
# ---------------------------------------------------------------------------
def linear_interp_matrix(nodes, n_pixels):
    """画素 0..n_pixels-1 の値をノードの値から線形補間する疎行列 (n_pixels, len(nodes))。"""
    p = np.arange(n_pixels, dtype=np.float64)
    j = np.clip(np.searchsorted(nodes, p, side="right") - 1, 0, len(nodes) - 2)
    t = (p - nodes[j]) / (nodes[j + 1] - nodes[j])
    rows = np.concatenate([np.arange(n_pixels), np.arange(n_pixels)])
    cols = np.concatenate([j, j + 1])
    vals = np.concatenate([1.0 - t, t])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n_pixels, len(nodes)))


def upsample_nodes(q, xs, ys, img_w, img_h):
    """ノードの値 (N, M) を双線形補間で画素ごとの値 (img_h, img_w) にする。"""
    if len(xs) == img_w and len(ys) == img_h:
        return q.astype(np.float32)   # 画素ごとのメッシュなら補間は不要
    wy = linear_interp_matrix(ys, img_h)          # (h, N)
    wx = linear_interp_matrix(xs, img_w)          # (w, M)
    tmp = wy @ q                                  # (h, M)
    return np.asarray((wx @ tmp.T).T, dtype=np.float32)   # (h, w)


def paint_identity(map_x, map_y, box):
    """逆写像の box の画素を恒等（動かさない）にする。"""
    img_h, img_w = map_x.shape
    u0, u1, v0, v1 = box_pixel_range(box, img_w, img_h)
    if u0 >= u1 or v0 >= v1:
        return
    map_x[v0:v1, u0:u1] = np.arange(u0, u1, dtype=np.float32)[None, :]
    map_y[v0:v1, u0:u1] = np.arange(v0, v1, dtype=np.float32)[:, None]


def build_mesh_backward_map(img_h, img_w, clusters, protected_boxes, stride=1,
                            solver="auto", tol=1e-8):
    """
    メッシュ方式の cv2.remap 用の逆写像を作る。

    protected_boxes: 恒等で固定する領域（中・大物体、ignored 領域）。
                     拡大しない小物体（倍率 1 のクラスタ）はこの関数の中で追加する。
    stride         : ノードの間隔[px]。1 なら画素ごと（補間による誤差なし）
    戻り値: (map_x, map_y, 裏返りのセル数)
    """
    # 変形するクラスタがなければ恒等写像
    if not any(is_changed(c) for c in clusters):
        mx, my = identity_map(img_h, img_w)
        return mx, my, 0

    identity_boxes = list(np.asarray(protected_boxes).reshape(-1, 4))
    identity_boxes += [c["src"] for c in clusters if not is_changed(c)]

    # メッシュで背景の逆写像を解く
    xs, ys = make_node_coords(img_w, stride), make_node_coords(img_h, stride)
    fixed, tx, ty = node_constraints(xs, ys, clusters, identity_boxes)
    qx, qy = solve_free_nodes(fixed, tx, ty, solver, tol)
    n_fold = count_foldovers(xs, ys, qx, qy)

    # 画素ごとに広げ、物体の部分は解析的な値で厳密にする
    map_x = upsample_nodes(qx, xs, ys, img_w, img_h)
    map_y = upsample_nodes(qy, xs, ys, img_w, img_h)
    for c in clusters:
        if is_changed(c):
            paint_similarity(map_x, map_y, c)
    for box in identity_boxes:
        paint_identity(map_x, map_y, box)
    return map_x, map_y, n_fold


def apply_mesh_oracle_zoom(img, clusters, protected_boxes, stride=1, solver="auto", tol=1e-8,
                           interpolation=cv2.INTER_LINEAR):
    """メッシュ方式で画像を変形する。戻り値は (変形後の画像, 裏返りのセル数)。"""
    h, w = img.shape[:2]
    map_x, map_y, n_fold = build_mesh_backward_map(h, w, clusters, protected_boxes,
                                                   stride, solver, tol)
    out = cv2.remap(img, map_x, map_y, interpolation=interpolation,
                    borderMode=cv2.BORDER_REPLICATE)
    return out, n_fold


# ---------------------------------------------------------------------------
# 動作確認（layout.make_test_scene の合成画像）
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import math
    import time

    from oracle.layout import compute_oracle_layout, make_test_scene
    from oracle.transform import apply_oracle_zoom, check_layout, forward_transform_box

    rng = np.random.default_rng(0)
    edge_scale = math.sqrt(2.0)
    margin = 1.0
    img, targets, protected, colors = make_test_scene(rng)
    h, w = img.shape[:2]
    clusters = compute_oracle_layout(targets, protected, w, h, edge_scale, margin=margin)
    check_layout(targets, protected, clusters, edge_scale, margin, w, h)

    # 画素ごとのメッシュを、直接法とマルチグリッド法の両方で解いて差を見る
    mx_d, my_d, nf = build_mesh_backward_map(h, w, clusters, protected, stride=1, solver="direct")
    mx_a, my_a, _ = build_mesh_backward_map(h, w, clusters, protected, stride=1, solver="amg")
    print(f"direct vs amg: max diff = {max(np.abs(mx_d - mx_a).max(), np.abs(my_d - my_a).max()):.2e} px, "
          f"foldover cells = {nf}")

    out = cv2.remap(img, mx_d, my_d, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # 拡大後の物体の中心の色が元の物体の色と同じか（目標倍率どおりに拡大されているか）
    for c in clusters:
        for m in c["members"]:
            nb = forward_transform_box(targets[m], c)
            u, v = int((nb[0] + nb[2]) / 2), int((nb[1] + nb[3]) / 2)
            assert np.abs(out[v, u].astype(int) - colors[m]).max() <= 1, (m, out[v, u], colors[m])
    # 保護物体（青）は動いていないか
    p = protected[0].astype(int)
    assert np.array_equal(out[p[1]:p[3], p[0]:p[2]], img[p[1]:p[3], p[0]:p[2]])

    # 元画像・上書き方式・メッシュ方式を並べて保存（plt.show は使わない）
    over = apply_oracle_zoom(img, clusters)
    cv2.imwrite("oracle_mesh_warp_test.png", np.concatenate([img, over, out], axis=1))

    # 元解像度に近い大きさでの処理時間の目安（画素ごと・マルチグリッド法）
    big = cv2.resize(img, (2000, 1500))
    sc = 2000 / 640
    cl_big = compute_oracle_layout(targets * sc, protected * sc, 2000, 1500, edge_scale, margin=margin)
    t0 = time.time()
    _, nf = apply_mesh_oracle_zoom(big, cl_big, protected * sc, stride=1)
    print(f"2000x1500 stride=1: {time.time() - t0:.1f}s, foldover cells={nf}")
    print("all checks passed")