"""
oracle/transform.py

配置済みのクラスタ（layout.py の出力）にもとづく「座標の変換」と「上書き方式の変形」。
  - ボックスの順変換（元画像 → 変形後）と逆変換（変形後 → 元画像）。相似変換なので近似なし
  - 逆写像の dst 部分に相似変換を書き込む処理（上書き方式とメッシュ方式で共通）
  - 上書き方式: dst の中を拡大した物体で上書きし、dst の外は元画像のまま

座標の約束:
  - ボックスは連続座標の [x0, y0, x1, y1]（画素 i は [i, i+1) を占める）。
  - cv2.remap の参照座標は「画素中心 = 整数」なので、変換時に 0.5 ずらす。

動作確認: プロジェクトの直下で  python -m oracle.transform

前回からの変更点:
  - oracle_zoom_core.py の「変形とボックスの変換」の部分をこのファイルに分けた（関数の中身は同じ）
  - 動作確認用の _check_layout を check_layout としてこのファイルに移した
  - is_changed を、倍率 1 でも位置が動いたグループ（ずらす方式）を含むように広げた
  - find_cluster_for_point で、物体ごとの移動後の枠（parts）があればそれで探すようにした
"""

import math

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 画像の変形（上書き方式）とボックスの変換
# ---------------------------------------------------------------------------
def cluster_factors(cluster):
    """クラスタの x, y 方向の倍率（相似拡大なので両者は等しいが、数値誤差を避けて個別に計算）。"""
    sx0, sy0, sx1, sy1 = cluster["src"]
    dx0, dy0, dx1, dy1 = cluster["dst"]
    return (dx1 - dx0) / (sx1 - sx0), (dy1 - dy0) / (sy1 - sy0)


def is_changed(cluster):
    """
    そのクラスタ（グループ）が実際に変形・移動しているか。
    倍率が 1 より大きいか、dst が src と違う（ずらす方式で動いた）ときに True。
    ずらさない方式では、倍率 1 のクラスタは dst = src なので False になる（前と同じ）。
    """
    if cluster["scale"] > 1.0 + 1e-9:
        return True
    return not np.allclose(cluster["dst"], cluster["src"], atol=1e-6)


def box_pixel_range(box, img_w, img_h):
    """画素中心 (u + 0.5) が box に入る画素の範囲 (u0, u1, v0, v1) を返す（終端は含まない）。"""
    x0, y0, x1, y1 = box
    u0, u1 = max(math.ceil(x0 - 0.5), 0), min(math.ceil(x1 - 0.5), img_w)
    v0, v1 = max(math.ceil(y0 - 0.5), 0), min(math.ceil(y1 - 0.5), img_h)
    return u0, u1, v0, v1


def paint_similarity(map_x, map_y, cluster):
    """逆写像の dst の画素に、src への相似変換をそのまま書き込む（近似なし）。"""
    img_h, img_w = map_x.shape
    u0, u1, v0, v1 = box_pixel_range(cluster["dst"], img_w, img_h)
    if u0 >= u1 or v0 >= v1:
        return
    kx, ky = cluster_factors(cluster)
    sx0, sy0 = cluster["src"][0], cluster["src"][1]
    dx0, dy0 = cluster["dst"][0], cluster["dst"][1]
    us = np.arange(u0, u1, dtype=np.float64)
    vs = np.arange(v0, v1, dtype=np.float64)
    # 連続座標で逆変換し、remap の画素中心の約束に合わせて 0.5 引く
    src_x = (sx0 + (us + 0.5 - dx0) / kx - 0.5).astype(np.float32)
    src_y = (sy0 + (vs + 0.5 - dy0) / ky - 0.5).astype(np.float32)
    map_x[v0:v1, u0:u1] = src_x[None, :]
    map_y[v0:v1, u0:u1] = src_y[:, None]


def identity_map(img_h, img_w):
    """何も変形しない逆写像（出力画素 = 参照画素）。"""
    return np.meshgrid(np.arange(img_w, dtype=np.float32), np.arange(img_h, dtype=np.float32))


def build_backward_map(img_h, img_w, clusters):
    """
    上書き方式の cv2.remap 用の逆写像（出力画素 → 元画像の参照座標）を作る。
    dst の外は恒等写像、dst の中は src への相似変換。
    """
    map_x, map_y = identity_map(img_h, img_w)
    for c in clusters:
        if is_changed(c):
            paint_similarity(map_x, map_y, c)
    return map_x, map_y


def apply_oracle_zoom(img, clusters, interpolation=cv2.INTER_LINEAR):
    """上書き方式で画像を変形する（dst の中を拡大した物体で上書き）。"""
    h, w = img.shape[:2]
    map_x, map_y = build_backward_map(h, w, clusters)
    return cv2.remap(img, map_x, map_y, interpolation=interpolation,
                     borderMode=cv2.BORDER_REPLICATE)


def forward_transform_box(box, cluster):
    """元画像のボックスを変形後の座標へ移す（クラスタの相似変換をそのまま適用、近似なし）。"""
    kx, ky = cluster_factors(cluster)
    sx0, sy0 = cluster["src"][0], cluster["src"][1]
    dx0, dy0 = cluster["dst"][0], cluster["dst"][1]
    x0, y0, x1, y1 = box
    return np.array([dx0 + (x0 - sx0) * kx, dy0 + (y0 - sy0) * ky,
                     dx0 + (x1 - sx0) * kx, dy0 + (y1 - sy0) * ky])


def inverse_transform_box(box, cluster):
    """変形後の座標のボックスを元画像の座標へ戻す（forward_transform_box の逆）。"""
    kx, ky = cluster_factors(cluster)
    sx0, sy0 = cluster["src"][0], cluster["src"][1]
    dx0, dy0 = cluster["dst"][0], cluster["dst"][1]
    x0, y0, x1, y1 = box
    return np.array([sx0 + (x0 - dx0) / kx, sy0 + (y0 - dy0) / ky,
                     sx0 + (x1 - dx0) / kx, sy0 + (y1 - dy0) / ky])


def find_cluster_for_point(x, y, clusters):
    """
    点 (x, y)（変形後の座標）を含む、変形・移動のあったクラスタを返す。なければ None。
    クラスタに物体ごとの移動後の枠（parts）があればそれで探し、なければ dst で探す。
    複数に入るときは、いちばん小さい枠のクラスタを選ぶ（小物体を優先するため）。
    """
    best, best_area = None, np.inf
    for c in clusters:
        if not is_changed(c):
            continue
        for box in c.get("parts", [c["dst"]]):
            if box[0] <= x < box[2] and box[1] <= y < box[3]:
                area = (box[2] - box[0]) * (box[3] - box[1])
                if area < best_area:
                    best, best_area = c, area
    return best


# ---------------------------------------------------------------------------
# 動作確認用のチェック（layout / transform / mesh_warp の確認で共通に使う）
# ---------------------------------------------------------------------------
def check_layout(targets, protected, clusters, edge_scale, margin, img_w, img_h):
    """配置が仕様を満たしているかを確かめる（満たさなければ AssertionError）。"""
    from oracle.layout import pairwise_overlap   # 確認のときだけ使うので、ここで読み込む
    assert sorted(m for c in clusters for m in c["members"]) == list(range(len(targets)))
    for c in clusters:
        src, dst = c["src"], c["dst"]
        # dst は src を含み、画像内に収まる
        assert dst[0] <= src[0] + 1e-6 and dst[1] <= src[1] + 1e-6
        assert dst[2] >= src[2] - 1e-6 and dst[3] >= src[3] - 1e-6
        assert dst[0] >= -1e-6 and dst[1] >= -1e-6
        assert dst[2] <= img_w + 1e-6 and dst[3] <= img_h + 1e-6
        # 変形したクラスタは保護領域に当たらない
        if is_changed(c):
            assert not pairwise_overlap(dst[None], protected, margin).any()
        # 各物体は辺がちょうど scale 倍、縦横比も同じ、逆変換で元に戻る
        for m in c["members"]:
            ob = targets[m]
            nb = forward_transform_box(ob, c)
            assert abs((nb[2] - nb[0]) - c["scale"] * (ob[2] - ob[0])) < 1e-6
            assert abs((nb[3] - nb[1]) - c["scale"] * (ob[3] - ob[1])) < 1e-6
            assert np.allclose(inverse_transform_box(nb, c), ob)
        assert c["scale"] <= edge_scale + 1e-9
    # 変形したクラスタの dst は、他のどのクラスタの dst とも重ならない
    dsts = np.stack([c["dst"] for c in clusters])
    changed = [i for i, c in enumerate(clusters) if is_changed(c)]
    ov = pairwise_overlap(dsts[changed], dsts, margin)
    for r, i in enumerate(changed):
        ov[r, i] = False
    assert not ov.any()




if __name__ == "__main__":
    from oracle.layout import compute_oracle_layout, make_test_scene

    rng = np.random.default_rng(0)
    edge_scale = math.sqrt(2.0)
    margin = 1.0
    img, targets, protected, colors = make_test_scene(rng)
    h, w = img.shape[:2]
    clusters = compute_oracle_layout(targets, protected, w, h, edge_scale, margin=margin)
    check_layout(targets, protected, clusters, edge_scale, margin, w, h)

    # 上書き方式で変形し、拡大後の物体の中心の色が元の物体の色と同じか確かめる
    out = apply_oracle_zoom(img, clusters)
    for c in clusters:
        for m in c["members"]:
            nb = forward_transform_box(targets[m], c)
            u, v = int((nb[0] + nb[2]) / 2), int((nb[1] + nb[3]) / 2)
            assert np.abs(out[v, u].astype(int) - colors[m]).max() <= 1, (m, out[v, u], colors[m])

    # 元画像と変形後の画像を並べて保存（plt.show は使わない）
    vis_src, vis_dst = img.copy(), out.copy()
    for c in clusters:
        for m in c["members"]:
            ob = targets[m].astype(int)
            nb = forward_transform_box(targets[m], c).round().astype(int)
            cv2.rectangle(vis_src, tuple(ob[:2]), tuple(ob[2:] - 1), (0, 255, 0), 1)
            cv2.rectangle(vis_dst, tuple(nb[:2]), tuple(nb[2:] - 1), (0, 255, 0), 1)
    cv2.imwrite("oracle_transform_test.png", np.concatenate([vis_src, vis_dst], axis=1))
    print("all checks passed")