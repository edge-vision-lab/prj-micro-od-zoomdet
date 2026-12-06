"""
oracle/shift_warp.py

「物体をずらす方式」の変形（行列計算）。配置の規則は shift_layout.py。

考え方（順写像で解く）:
  - 元画像の画素ごとにノードを置き、各ノードが出力画像のどこへ移るか（順写像 f）を求める。
  - グループに属する画素は、そのグループの相似変換 f(P) = s (P - c) + c + t に従う。
    倍率 s は決まっていて、ずらす量 t（グループごとに x, y 1 つずつ）が未知数。
    端に貼り付けるグループは、その軸の t を固定値にする。
  - 外周の背景画素は動かさない（f(P) = P）。
  - それ以外の背景画素は、隣り合う画素どうしの位置の差が元の差にできるだけ近くなるように決める。
        E = Σ_{隣り合う i, j} { (f_i - f_j) - (P_i - P_j) }^2   を最小化
    （= 背景をできるだけ元の形のまま保つ。グラフラプラシアン L を使うと E = (f - P)^T L (f - P)）
  - 未知数 z（背景画素の位置とグループのずらす量）を使って f = A z + b と書くと、
    最小化の条件は連立一次方程式  A^T L A z = A^T L (P - b)  になる。x と y は別々に解ける。
  - 上の E だけだと、背景を元の形に保とうとする力と物体どうしを押し離す力が釣り合い、
    接している物体どうしが少し重なる。そこで、解いたあとに重なった（または元のすき間の 0.3 倍より
    近づいた）物体の組を見つけ、その 2 つのずらす量に「すき間を元の 0.3 倍以上あける」罰則項
    K (t_j - t_i - r)^2 を加えて解き直すことを、重なりがなくなるまで繰り返す。
    画像の外へはみ出したグループにも、端の内側に戻す罰則項を同じように加える。
    罰則項はグループの未知数だけに関わるので、解き直しは速い。
  - 解いた順写像から、cv2.remap 用の逆写像（出力 → 元画像）を反復で求める。
  - 最後に、各物体の部分は相似変換の逆をそのまま書き込んで厳密にする。

座標の約束:
  - 画素 u の中心を連続座標 P = u + 0.5 とする（ボックスの座標と同じ約束）。
  - cv2.remap に渡すときは 0.5 引いて画素の添字に戻す。

結果の確認用に返す情報（info）:
  n_fold          : 順写像のヤコビアンの行列式が 0 以下（裏返り）のセル数
  n_overlap_pairs : 移動後に重なってしまったグループの組の数
  n_out_of_image  : 移動後に画像の外へはみ出したグループの数
  inv_residual    : 逆写像の誤差（物体以外の画素での |f(q) - P| の最大値[px]）

動作確認: プロジェクトの直下で  python -m oracle.shift_warp

前回からの変更点:
  - apply_shift_warp の逆写像を作る部分を build_shift_backward_map に分けた（計算の中身は同じ）。
    画像なしで逆写像だけを作れるので、検出結果を元の座標へ戻すためのメッシュの保存・作り直しに使う
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg

import cv2

from oracle.layout import pairwise_overlap
from oracle.mesh_warp import AMG_THRESHOLD, assemble_laplacian_matrix, solve_linear_system
from oracle.transform import box_pixel_range, identity_map, paint_similarity


# ---------------------------------------------------------------------------
# 連立方程式を作って解く
# ---------------------------------------------------------------------------
def owner_map(img_h, img_w, groups):
    """各画素がどのグループに属するか（属さない背景は -1）。画素中心がメンバーのボックスに入れば属する。"""
    owner = np.full((img_h, img_w), -1, dtype=np.int32)
    for gi, g in enumerate(groups):
        for box in g["boxes"]:
            u0, u1, v0, v1 = box_pixel_range(box, img_w, img_h)
            owner[v0:v1, u0:u1] = gi
    return owner


def border_mask(img_h, img_w):
    """画像の外周の画素。"""
    m = np.zeros((img_h, img_w), dtype=bool)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = True
    return m


def build_affine_parametrization(owner, border, pos, groups, axis):
    """
    1 軸ぶんの f = A z + b を作る。
    pos: 各画素の連続座標（この軸）, axis: "x" か "y"
    戻り値: (A, b, 自由なグループの添字の list, 背景の未知数の数)
    """
    n = owner.size
    own, pos = owner.ravel(), pos.ravel()
    k = 0 if axis == "x" else 1

    # 背景の未知数（外周以外の背景画素）
    free_bg = (own < 0) & ~border.ravel()
    bg_idx = np.where(free_bg)[0]
    n_bg = len(bg_idx)

    # ずらす量が未知のグループ
    free_groups = [gi for gi, g in enumerate(groups) if g["t_fixed"][axis] is None]
    var_of_group = {gi: n_bg + j for j, gi in enumerate(free_groups)}

    rows, cols = [bg_idx], [np.arange(n_bg)]
    b = np.where(own < 0, pos, 0.0)   # 外周の背景は f = P、未知の背景は b = 0
    b[bg_idx] = 0.0
    for gi, g in enumerate(groups):
        pix = np.where(own == gi)[0]
        if len(pix) == 0:
            continue
        s, c = g["scale"], g["center"][k]
        b[pix] = s * (pos[pix] - c) + c                 # 相似変換の、ずらす量以外の部分
        if gi in var_of_group:
            rows.append(pix)
            cols.append(np.full(len(pix), var_of_group[gi]))
        else:
            b[pix] += g["t_fixed"][axis]                # 端に貼り付けるグループは固定値
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    a = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n_bg + len(free_groups)))
    return a, b, free_groups, n_bg


class AxisSolver:
    """
    1 軸ぶんの連立方程式  (A^T L A + K C) z = A^T L (P - b) + K d  を解く。
    K C, K d は「物体どうしを重ねない」ための罰則項（add_pair で加える）。
    1 回目はマルチグリッド法（または直接法）で解き、2 回目以降はその階層を前処理に使った
    共役勾配法で、前回の解から解き直す（罰則項はグループの未知数だけに関わるので、すぐ収束する）。
    """

    def __init__(self, owner, border, pos, groups, axis, solver, tol):
        self.a, self.b, self.free_groups, self.n_bg = build_affine_parametrization(
            owner, border, pos, groups, axis)
        self.groups, self.axis = groups, axis
        self.var_of_group = {gi: self.n_bg + j for j, gi in enumerate(self.free_groups)}
        lap = assemble_laplacian_matrix(owner.shape)
        self.m0 = (self.a.T @ lap @ self.a).tocsr()
        self.rhs0 = self.a.T @ (lap @ (pos.ravel() - self.b))
        self.n_var = self.m0.shape[0]
        self.penalty_rows, self.penalty_cols, self.penalty_vals = [], [], []
        self.penalty_rhs = np.zeros(self.n_var)
        self.solver, self.tol = solver, tol
        self.precond, self.z = None, None

    def t_value(self, gi):
        """グループ gi のずらす量が固定値ならその値（gi が None なら 0）。未知数なら None。"""
        if gi is None:
            return 0.0
        if gi in self.var_of_group:
            return None
        return self.groups[gi]["t_fixed"][self.axis]

    def add_pair(self, gi, gj, r, weight):
        """
        罰則項 weight * (t_j - t_i - r)^2 を加える（t_j - t_i = r に近づける）。
        片方のずらす量が固定値なら、その分を右辺に移す。
        gi か gj に None を渡すと、そちらを 0 とみなす（画像の端の条件に使う）。
        """
        vi, vj = self.var_of_group.get(gi), self.var_of_group.get(gj)
        ti, tj = self.t_value(gi), self.t_value(gj)
        # (t_j - t_i - r)^2 を、未知数の部分と定数の部分に分ける
        coef = {}
        const = -r
        if vj is not None:
            coef[vj] = coef.get(vj, 0.0) + 1.0
        else:
            const += tj
        if vi is not None:
            coef[vi] = coef.get(vi, 0.0) - 1.0
        else:
            const -= ti
        for va, ca in coef.items():
            for vb, cb in coef.items():
                self.penalty_rows.append(va)
                self.penalty_cols.append(vb)
                self.penalty_vals.append(weight * ca * cb)
            self.penalty_rhs[va] -= weight * ca * const

    def matrix(self):
        """罰則項を含めた係数行列。"""
        if not self.penalty_vals:
            return self.m0
        pen = sp.csr_matrix((self.penalty_vals, (self.penalty_rows, self.penalty_cols)),
                            shape=(self.n_var, self.n_var))
        return (self.m0 + pen).tocsr()

    def solve(self):
        """解いて、順写像 f（1 次元）を返す。"""
        m, rhs = self.matrix(), self.rhs0 + self.penalty_rhs
        if self.z is None:
            self.z = self.first_solve(m, rhs)
        elif self.precond is None:
            (self.z,) = solve_linear_system(m, [rhs], "direct", self.tol)
        else:
            self.z, _ = cg(m, rhs, x0=self.z, M=self.precond, rtol=self.tol, maxiter=2000)
        return self.a @ self.z + self.b

    def first_solve(self, m, rhs):
        """1 回目: マルチグリッド法なら階層を前処理用に残しておく。"""
        use_amg = self.solver == "amg" or (self.solver == "auto" and m.shape[0] > AMG_THRESHOLD)
        if not use_amg:
            (z,) = solve_linear_system(m, [rhs], "direct", self.tol)
            return z
        import pyamg
        ml = pyamg.smoothed_aggregation_solver(m, symmetry="symmetric")
        self.precond = ml.aspreconditioner()
        return ml.solve(rhs, tol=self.tol, accel="cg")

    def translations(self):
        """自由なグループのずらす量。"""
        return {gi: float(self.z[v]) for gi, v in self.var_of_group.items()}


# ---------------------------------------------------------------------------
# 物体どうしを重ねないための条件
# ---------------------------------------------------------------------------
def member_boxes(groups):
    """すべてのメンバーのボックスと、その属するグループの番号を並べる。"""
    boxes, owners = [], []
    for gi, g in enumerate(groups):
        boxes += list(g["boxes"])
        owners += [gi] * len(g["boxes"])
    return np.array(boxes).reshape(-1, 4), np.array(owners, dtype=int)


def separation_axis(a, b):
    """
    元画像で離れている向き（x / y）と、a が b の手前（左・上）かどうか、元のすき間を返す。
    両方の向きで離れていれば、すき間の大きい向きを使う。
    """
    gx = max(b[0] - a[2], a[0] - b[2])
    gy = max(b[1] - a[3], a[1] - b[3])
    if gx >= gy:
        return "x", a[0] < b[0], max(gx, 0.0)
    return "y", a[1] < b[1], max(gy, 0.0)


def pair_requirement(groups, gi, gj, box_i, box_j, axis, i_first, gap, min_ratio):
    """
    「i の後ろの端と j の前の端の間を、元のすき間の min_ratio 倍以上あける」を
    t_j - t_i >= r の形にしたときの r（i_first でないときは i と j を入れ替えて呼ぶ）。
    """
    k = 0 if axis == "x" else 1
    gi_, gj_ = groups[gi], groups[gj]
    end_i = gi_["scale"] * (box_i[k + 2] - gi_["center"][k]) + gi_["center"][k]   # t を除いた後ろの端
    start_j = gj_["scale"] * (box_j[k] - gj_["center"][k]) + gj_["center"][k]     # t を除いた前の端
    return min_ratio * gap - (start_j - end_i)


def find_violations(groups, min_ratio, tol=1e-3):
    """
    移動後に「重なっている、または元のすき間の min_ratio 倍より近い」メンバーの組を見つける。
    戻り値: [(axis, 前のグループ, 後ろのグループ, 前のボックス, 後ろのボックス, 元のすき間)]
    """
    boxes, owners = member_boxes(groups)
    if len(boxes) < 2:
        return []
    dst = np.stack([similarity_box(b, groups[o]) for b, o in zip(boxes, owners)])
    # 移動後に近い組の候補（もう一方の向きで重なっていて、こちらの向きで近い）
    near = pairwise_overlap(dst, dst, margin=0.0)
    out = []
    for i, j in zip(*np.where(np.triu(near, 1))):
        if owners[i] == owners[j]:
            continue
        axis, i_first, gap = separation_axis(boxes[i], boxes[j])
        a, b = (i, j) if i_first else (j, i)
        k = 0 if axis == "x" else 1
        if dst[b][k] - dst[a][k + 2] < min_ratio * gap - tol:
            out.append((axis, owners[a], owners[b], boxes[a], boxes[b], gap))
    return out


def find_out_of_image(groups, img_w, img_h, tol=1e-3):
    """
    移動後に画像の外へはみ出したグループと、内側に戻すための条件を返す。
    戻り値: [(axis, 前の番号, 後ろの番号, r)]  t_後ろ - t_前 >= r の形（None は 0 とみなす）
    """
    out = []
    for gi, g in enumerate(groups):
        s, c = g["scale"], g["center"]
        for k, axis, size in ((0, "x", img_w), (1, "y", img_h)):
            if g["t_fixed"][axis] is not None:
                continue
            start = s * (g["src"][k] - c[k]) + c[k]       # t を除いた前の端
            end = s * (g["src"][k + 2] - c[k]) + c[k]     # t を除いた後ろの端
            t = g["t"][k]
            if start + t < -tol:
                out.append((axis, None, gi, -start))      # t >= -start
            if end + t > size + tol:
                out.append((axis, gi, None, end - size))  # -t >= end - size
    return out


def solve_axes_with_separation(owner, border, px, py, groups, solver, tol,
                               min_ratio=0.3, weight=1e6, max_iter=20):
    """
    x, y の順写像を解き、移動後に重なった物体の組や画像の外へはみ出したグループがあれば、
    「元のすき間の min_ratio 倍以上あける」「画像の端の内側に収める」罰則項を加えて
    解き直す（どちらもなくなるまで）。
    戻り値: (fx, fy, 残った重なりの組とはみ出しの数)
    """
    solvers = {"x": AxisSolver(owner, border, px, groups, "x", solver, tol),
               "y": AxisSolver(owner, border, py, groups, "y", solver, tol)}
    added = set()
    for _ in range(max_iter + 1):
        f = {ax: s.solve() for ax, s in solvers.items()}
        for gi, g in enumerate(groups):
            g["t"] = np.array([solvers["x"].translations().get(gi, g["t_fixed"]["x"]),
                               solvers["y"].translations().get(gi, g["t_fixed"]["y"])])
        h, w = owner.shape
        violations = find_violations(groups, min_ratio)
        bounds = find_out_of_image(groups, w, h)
        new = [v for v in violations if (v[0], v[1], v[2], tuple(v[3]), tuple(v[4])) not in added]
        new_bounds = [b for b in bounds if b not in added]
        if not new and not new_bounds:
            break
        for axis, ga, gb, box_a, box_b, gap in new:
            r = pair_requirement(groups, ga, gb, box_a, box_b, axis, True, gap, min_ratio)
            solvers[axis].add_pair(ga, gb, r, weight)
            added.add((axis, ga, gb, tuple(box_a), tuple(box_b)))
        for axis, ga, gb, r in new_bounds:
            solvers[axis].add_pair(ga, gb, r, weight)
            added.add((axis, ga, gb, r))
    return f["x"].reshape(h, w), f["y"].reshape(h, w), len(violations) + len(bounds)


def solve_forward_map(img_h, img_w, groups, solver="auto", tol=1e-8):
    """
    順写像 (fx, fy)（連続座標）を求め、各グループに t と dst を入れる。
    戻り値: (fx, fy, 解き直しても残った重なりの組の数)
    """
    owner, border = owner_map(img_h, img_w, groups), border_mask(img_h, img_w)
    px, py = np.meshgrid(np.arange(img_w) + 0.5, np.arange(img_h) + 0.5)
    fx, fy, n_left = solve_axes_with_separation(owner, border, px, py, groups, solver, tol)
    for g in groups:
        g["dst"] = similarity_box(g["src"], g)
    return fx, fy, n_left


def similarity_box(box, g):
    """ボックスにグループの相似変換をかけた結果。"""
    s, c, t = g["scale"], g["center"], g["t"]
    box = np.asarray(box, dtype=np.float64)
    return np.concatenate([s * (box[:2] - c) + c + t, s * (box[2:] - c) + c + t])


# ---------------------------------------------------------------------------
# 順写像から逆写像を作る
# ---------------------------------------------------------------------------
def invert_forward_map(fx, fy, max_iter=300, stop=1e-3):
    """
    順写像 f（元 → 出力、連続座標）から、逆写像 q（出力 → 元、連続座標）を反復で求める。
    f(q) = P を q = P - d(q)（d = f - 元の位置）の形にして、q を繰り返し更新する。
    """
    h, w = fx.shape
    px, py = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    dx, dy = (fx - px).astype(np.float32), (fy - py).astype(np.float32)
    qx, qy = px - dx, py - dy   # 最初の推定
    for _ in range(max_iter):
        # 現在の推定 q での d を双線形補間で読む（remap の添字は連続座標 - 0.5）
        mx, my = (qx - 0.5).astype(np.float32), (qy - 0.5).astype(np.float32)
        sx = cv2.remap(dx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sy = cv2.remap(dy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        nx, ny = px - sx, py - sy
        change = max(np.abs(nx - qx).max(), np.abs(ny - qy).max())
        qx, qy = nx, ny
        if change < stop:
            break
    return qx, qy


def inverse_residual(fx, fy, qx, qy, skip):
    """逆写像の誤差 |f(q) - P| の最大値（skip の画素＝あとで厳密に書き込む物体の部分は除く）。"""
    h, w = fx.shape
    px, py = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    mx, my = (qx - 0.5).astype(np.float32), (qy - 0.5).astype(np.float32)
    rx = cv2.remap(fx.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - px
    ry = cv2.remap(fy.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - py
    r = np.hypot(rx, ry)[~skip]
    return float(r.max()) if r.size else 0.0


def paint_groups(map_x, map_y, groups):
    """
    各物体の出力位置に、相似変換の逆を厳密に書き込む。
    重なってしまった場合に小物体が見えるよう、倍率 1 のグループ → 拡大したグループの順、
    同じ中では面積の大きい順に書く（後に書いたものが上になる）。
    戻り値: 書き込んだ画素のマスク
    """
    h, w = map_x.shape
    painted = np.zeros((h, w), dtype=bool)
    order = sorted(groups, key=lambda g: (g["scale"] > 1,
                                          -(g["src"][2] - g["src"][0]) * (g["src"][3] - g["src"][1])))
    for g in order:
        for box in g["boxes"]:
            pseudo = {"src": box, "dst": similarity_box(box, g)}
            paint_similarity(map_x, map_y, pseudo)
            u0, u1, v0, v1 = box_pixel_range(pseudo["dst"], w, h)
            painted[v0:v1, u0:u1] = True
    return painted


# ---------------------------------------------------------------------------
# 結果の確認
# ---------------------------------------------------------------------------
def count_foldovers_forward(fx, fy):
    """順写像の隣り合う画素の差からヤコビアンの行列式を求め、0 以下のセル数を返す。"""
    a, c = np.diff(fx, axis=1)[:-1], np.diff(fy, axis=1)[:-1]
    b, d = np.diff(fx, axis=0)[:, :-1], np.diff(fy, axis=0)[:, :-1]
    return int(np.sum(a * d - b * c <= 0))


def check_groups(groups, img_w, img_h, tol=0.5):
    """移動後に重なったグループの組の数と、画像の外へはみ出したグループの数を数える。"""
    dst_boxes, owners = [], []
    n_out = 0
    for gi, g in enumerate(groups):
        boxes = [similarity_box(b, g) for b in g["boxes"]]
        dst_boxes += boxes
        owners += [gi] * len(boxes)
        d = g["dst"]
        if d[0] < -tol or d[1] < -tol or d[2] > img_w + tol or d[3] > img_h + tol:
            n_out += 1
    if not dst_boxes:
        return 0, n_out
    ov = pairwise_overlap(np.stack(dst_boxes), np.stack(dst_boxes), margin=-tol)
    owners = np.array(owners)
    pairs = {(min(owners[i], owners[j]), max(owners[i], owners[j]))
             for i, j in zip(*np.where(ov)) if owners[i] != owners[j]}
    return len(pairs), n_out


def build_shift_backward_map(img_h, img_w, groups, solver="auto", tol=1e-8):
    """
    物体をずらす方式の cv2.remap 用の逆写像（出力画素 → 元画像の参照座標）を作る。画像は使わない。
    groups には t と dst が入る（apply_shift_warp と同じ）。
    戻り値: (map_x, map_y, info の dict, 恒等か)
      恒等か: 拡大するグループがなく、何も動かないとき True（このとき map は恒等写像）
    """
    if not any(g["scale"] > 1 for g in groups):
        # 拡大するものがなければ何も動かない（解いても恒等写像になる）
        for g in groups:
            g["t"], g["dst"] = np.zeros(2), g["src"].copy()
        map_x, map_y = identity_map(img_h, img_w)
        return map_x, map_y, {"n_fold": 0, "n_overlap_pairs": 0, "n_out_of_image": 0,
                              "inv_residual": 0.0}, True

    fx, fy, n_left = solve_forward_map(img_h, img_w, groups, solver, tol)
    qx, qy = invert_forward_map(fx, fy)
    map_x, map_y = (qx - 0.5).astype(np.float32), (qy - 0.5).astype(np.float32)
    painted = paint_groups(map_x, map_y, groups)

    n_overlap, n_out = check_groups(groups, img_w, img_h)
    info = {"n_fold": count_foldovers_forward(fx, fy), "n_overlap_pairs": n_overlap,
            "n_out_of_image": n_out, "inv_residual": inverse_residual(fx, fy, qx, qy, painted)}
    return map_x, map_y, info, False


def apply_shift_warp(img, groups, solver="auto", tol=1e-8):
    """
    物体をずらす方式で画像を変形する。groups には t と dst が入る。
    戻り値: (変形後の画像, info の dict)
    """
    h, w = img.shape[:2]
    map_x, map_y, info, identity = build_shift_backward_map(h, w, groups, solver, tol)
    if identity:
        return img.copy(), info
    out = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, info


# ---------------------------------------------------------------------------
# 動作確認（物体が密集・接触・重なり・端に接する合成画像）
# ---------------------------------------------------------------------------
def _make_dense_scene(rng, img_w=480, img_h=320):
    """背景が市松模様、小物体が横に接して並ぶ・中物体と重なる・端に接する合成画像。"""
    yy, xx = np.mgrid[0:img_h, 0:img_w]
    img = np.where(((xx // 8 + yy // 8) % 2 == 0)[..., None], 170, 90).astype(np.uint8).repeat(3, axis=2)
    targets = [[60 + 20 * i, 100, 80 + 20 * i, 120] for i in range(6)]   # 接して並ぶ 6 個
    targets += [[0, 200, 24, 224], [300, 150, 320, 170], [340, 40, 360, 60]]
    protected = [[310, 140, 380, 200],    # 中物体（小物体 [300,150,...] と重なる）
                 [200, 230, 300, 300]]    # 中物体（何とも重ならない）
    targets, protected = np.array(targets, float), np.array(protected, float)
    colors = rng.integers(0, 256, size=(len(targets) + len(protected), 3))
    for b, col in zip(np.concatenate([protected, targets]),
                      np.concatenate([colors[len(targets):], colors[:len(targets)]])):
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]) - 1, int(b[3]) - 1),
                      tuple(int(v) for v in col), thickness=-1)
    return img, targets, protected, colors


if __name__ == "__main__":
    import math
    import time

    from oracle.shift_layout import compute_shift_layout

    rng = np.random.default_rng(0)
    edge_scale = math.sqrt(2.0)
    img, targets, protected, colors = _make_dense_scene(rng)
    h, w = img.shape[:2]
    groups = compute_shift_layout(targets, protected, w, h, edge_scale)

    t0 = time.time()
    out, info = apply_shift_warp(img, groups, solver="direct")
    print(f"solve: {time.time() - t0:.2f}s info={info}")

    all_boxes = np.concatenate([targets, protected])
    for g in groups:
        for m, box in zip(g["members"], g["boxes"]):
            nb = similarity_box(box, g)
            # 小物体を含むグループは目標倍率どおり、それ以外は倍率 1（大きさが変わらない）
            want = edge_scale if g["n_small"] > 0 and g["reason"] == "none" else 1.0
            assert abs((nb[2] - nb[0]) - want * (box[2] - box[0])) < 1e-6
            # 小物体の拡大後の中心の色が元の色と同じか
            if m < len(targets):
                u, v = int((nb[0] + nb[2]) / 2), int((nb[1] + nb[3]) / 2)
                assert np.abs(out[v, u].astype(int) - colors[m]).max() <= 1, (m, out[v, u], colors[m])
        print(f"members={g['members']} scale={g['scale']:.3f} t={np.round(g['t'], 2)} "
              f"dst={np.round(g['dst'], 1)}")
    assert info["n_overlap_pairs"] == 0, info
    cv2.imwrite("oracle_shift_warp_test.png", np.concatenate([img, out], axis=1))

    # 元解像度に近い大きさでの処理時間の目安（マルチグリッド法）
    sc = 4.0
    big = cv2.resize(img, (w * 4, h * 4), interpolation=cv2.INTER_NEAREST)
    groups_big = compute_shift_layout(targets * sc, protected * sc, w * 4, h * 4, edge_scale)
    t0 = time.time()
    _, info_big = apply_shift_warp(big, groups_big)
    print(f"{w * 4}x{h * 4}: {time.time() - t0:.1f}s info={info_big}")
    print("all checks passed")