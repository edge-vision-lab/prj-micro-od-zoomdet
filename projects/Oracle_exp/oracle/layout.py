"""
oracle/layout.py

オラクル拡大の「配置の規則」: どの小物体をまとめ、どこへ何倍で置くかを決める。
画像には触れない（変形は transform.py と mesh_warp.py）。

規則:
  - 小物体（拡大対象）をクラスタにまとめ、クラスタの外接矩形 src を
    倍率 s（辺の倍率 = sqrt(面積比)）で相似拡大した矩形 dst に置く。
  - dst は必ず src を含むように置く（元の物体が拡大後の物体の外に「残像」として残らないため）。
  - dst は画像外にはみ出さず、保護対象（中・大物体、ignored 領域、拡大しない小物体）にも重ならない。
  - 拡大後のクラスタ同士が重なる場合はクラスタを統合して置き直す。ただし統合した外接矩形が
    保護対象に当たる場合は統合せず、小さいクラスタから順に置く（先に置いた dst は後の障害物になる）。
  - 置けない場合は、まず位置をずらし（dst が src を含む範囲内）、それでも駄目なら倍率を二分探索で下げる。
  - 保護対象に元から接している（margin 以内の）小物体は拡大しない。

拡大できなかった理由（reason）:
  "touching_object"         : 中・大物体や ignored 領域に元から接している
  "touching_blocked_object" : 上の理由で拡大しない小物体に接している（連鎖）
  "no_space"                : 周りの物体が近く、目標倍率で置ける場所がない
  "image_too_small"         : クラスタが大きすぎて、目標倍率では画像に収まらない
  "none"                    : 目標倍率どおり拡大できた

座標の約束: ボックスは連続座標の [x0, y0, x1, y1]（COCO の bbox と同じく、画素 i は [i, i+1) を占める）。

動作確認: プロジェクトの直下で  python -m oracle.layout

前回からの変更点:
  - oracle_zoom_core.py の「配置」の部分をこのファイルに分けた（関数の中身は同じ）
  - 動作確認用の _check_layout は transform.py の check_layout に移した
"""

import cv2
import numpy as np
from scipy.sparse.csgraph import connected_components


# ---------------------------------------------------------------------------
# ボックス同士の判定
# ---------------------------------------------------------------------------
def pairwise_overlap(boxes_a, boxes_b, margin=0.0):
    """
    2組のボックスのすべての組について「重なる（または margin 以内に近い）」かを返す。

    boxes_a: (A, 4) の [x0, y0, x1, y1]
    boxes_b: (B, 4) の [x0, y0, x1, y1]
    margin : この距離[px]より近ければ重なりとみなす（0 なら接するだけは重ならない）
    戻り値 : (A, B) の bool 行列
    """
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=bool)
    # x 方向・y 方向の両方で区間が交わるとき重なり
    ox = (a[:, None, 0] < b[None, :, 2] + margin) & (b[None, :, 0] < a[:, None, 2] + margin)
    oy = (a[:, None, 1] < b[None, :, 3] + margin) & (b[None, :, 1] < a[:, None, 3] + margin)
    return ox & oy


def union_box(boxes):
    """複数ボックスをまとめて囲む外接矩形を返す。"""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.array([b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()])


def group_boxes_by_gap(boxes, gap):
    """
    すき間が gap[px] 以下のボックス同士を同じグループにする（連鎖も含めて連結成分で求める）。

    boxes: (N, 4)
    gap  : 隣り合うとみなす距離[px]。負の値なら最初は統合しない（全部ばらばら）
    戻り値: 長さ N のグループ番号
    """
    n = len(boxes)
    if n == 0:
        return np.zeros(0, dtype=int)
    if gap < 0:
        return np.arange(n)
    adj = pairwise_overlap(boxes, boxes, margin=gap)
    _, labels = connected_components(adj.astype(np.int8), directed=False)
    return labels


def split_touching_targets(target_boxes, protected_boxes, margin):
    """
    保護対象に元から接している小物体を見つける（その物体は拡大しない）。
    拡大しない小物体も動かないので保護対象になり、それに接する小物体も拡大できない（連鎖させる）。

    戻り値: 長さ N の reason の配列（"none" は拡大を試す物体）
    """
    n = len(target_boxes)
    reason = np.array(["none"] * n, dtype=object)
    if n == 0:
        return reason
    # 1 回目: 中・大物体や ignored 領域に接しているもの
    direct = pairwise_overlap(target_boxes, protected_boxes, margin).any(axis=1)
    reason[direct] = "touching_object"
    # 2 回目以降: 拡大しない小物体に接しているもの（増えなくなるまで繰り返す）
    while True:
        blocked = reason != "none"
        free = np.where(~blocked)[0]
        if len(free) == 0 or not blocked.any():
            break
        hit = pairwise_overlap(target_boxes[free], target_boxes[blocked], margin).any(axis=1)
        if not hit.any():
            break
        reason[free[hit]] = "touching_blocked_object"
    return reason


# ---------------------------------------------------------------------------
# クラスタ 1 つの配置（位置ずらし → 倍率を下げる）
# ---------------------------------------------------------------------------
def candidate_offsets(lo, hi, center, n_search):
    """
    1 軸ぶんの dst の左端（または上端）の候補を作る。
    中央に置いた位置を最優先し、許される範囲 [lo, hi] を n_search 等分した点も候補にする。
    """
    centered = float(np.clip(center, lo, hi))
    if hi - lo < 1e-9:
        return np.array([centered])
    grid = np.linspace(lo, hi, n_search)
    return np.unique(np.concatenate([[centered], grid]))


def try_place(src, scale, protected_boxes, img_w, img_h, margin, n_search):
    """
    倍率 scale のときに dst を置けるか試す。置けたら dst、置けなければ None を返す。

    条件:
      - dst は画像内に収まる
      - dst は src を含む（残像を出さないため）
      - dst は保護ボックスに margin 以内まで近づかない
    候補が複数あるときは、src の中心に合わせた位置に一番近いものを選ぶ。
    """
    sx0, sy0, sx1, sy1 = src
    dw, dh = scale * (sx1 - sx0), scale * (sy1 - sy0)
    if dw > img_w or dh > img_h:
        return None

    # dst の左端 x の範囲: dst が src を含み、かつ画像内に収まる
    x_lo, x_hi = max(sx1 - dw, 0.0), min(sx0, img_w - dw)
    y_lo, y_hi = max(sy1 - dh, 0.0), min(sy0, img_h - dh)
    if x_lo > x_hi + 1e-9 or y_lo > y_hi + 1e-9:
        return None

    # 中央に合わせたときの左上
    cx0 = 0.5 * (sx0 + sx1) - 0.5 * dw
    cy0 = 0.5 * (sy0 + sy1) - 0.5 * dh
    xs = candidate_offsets(x_lo, x_hi, cx0, n_search)
    ys = candidate_offsets(y_lo, y_hi, cy0, n_search)

    # すべての候補位置をまとめて作る
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()
    cands = np.stack([gx, gy, gx + dw, gy + dh], axis=1)

    # 保護ボックスに当たらない候補だけ残す
    if len(protected_boxes) > 0:
        ok = ~pairwise_overlap(cands, protected_boxes, margin).any(axis=1)
    else:
        ok = np.ones(len(cands), dtype=bool)
    if not ok.any():
        return None

    # 中央位置に一番近い候補を採用
    dist = (gx - cx0) ** 2 + (gy - cy0) ** 2
    dist[~ok] = np.inf
    return cands[int(np.argmin(dist))]


def failure_reason(src, scale_target, img_w, img_h):
    """目標倍率で置けなかった理由を決める（画像に収まらないのか、周りの物体が近いのか）。"""
    if scale_target * (src[2] - src[0]) > img_w or scale_target * (src[3] - src[1]) > img_h:
        return "image_too_small"
    return "no_space"


def place_cluster(src, scale_target, protected_boxes, img_w, img_h,
                  margin=1.0, n_search=9, n_bisect=10):
    """
    クラスタの dst と実際の倍率を決める。

    手順:
      1. 目標倍率で置けるか試す（位置ずらしも含む）
      2. 置けなければ、倍率を 1〜目標倍率の間で二分探索し、置ける最大の倍率を探す
      3. 倍率 1 では dst = src（何も変えない）

    戻り値: (dst, scale, status, reason)
      status: "full"（目標倍率どおり）/ "reduced"（倍率を下げた）/ "blocked"（倍率1のまま）
    """
    src = np.asarray(src, dtype=np.float64)
    if scale_target <= 1.0 + 1e-12:
        return src.copy(), 1.0, "full", "none"

    dst = try_place(src, scale_target, protected_boxes, img_w, img_h, margin, n_search)
    if dst is not None:
        return dst, scale_target, "full", "none"

    reason = failure_reason(src, scale_target, img_w, img_h)
    # 置ける倍率 lo と置けない倍率 hi の間を二分探索
    lo, hi, best = 1.0, scale_target, None
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        cand = try_place(src, mid, protected_boxes, img_w, img_h, margin, n_search)
        if cand is not None:
            lo, best = mid, cand
        else:
            hi = mid
    if best is None:
        return src.copy(), 1.0, "blocked", reason
    return best, lo, "reduced", reason


# ---------------------------------------------------------------------------
# 1 枚の画像全体の配置
# ---------------------------------------------------------------------------
def make_cluster(members, src, dst, scale, edge_scale, status, reason):
    """クラスタの情報を 1 つの dict にまとめる。"""
    return {"members": [int(m) for m in members], "src": np.asarray(src, dtype=np.float64),
            "dst": np.asarray(dst, dtype=np.float64), "scale": float(scale),
            "scale_target": float(edge_scale), "status": status, "reason": reason}


def place_all_clusters(target_boxes, idx, labels, protected_boxes, img_w, img_h,
                       edge_scale, margin, n_search, n_bisect):
    """グループ分け labels にしたがってクラスタを作り、それぞれ配置する。"""
    clusters = []
    for k in np.unique(labels):
        members = idx[labels == k]
        src = union_box(target_boxes[members])
        dst, s, status, reason = place_cluster(src, edge_scale, protected_boxes, img_w, img_h,
                                               margin, n_search, n_bisect)
        clusters.append(make_cluster(members, src, dst, s, edge_scale, status, reason))
    return clusters


def place_sequentially(group, obstacles, img_w, img_h, edge_scale, margin, n_search, n_bisect):
    """
    統合できないクラスタの組を、小さいものから 1 つずつ置く。
    先に置いたクラスタの dst は、後のクラスタにとって障害物になる。
    戻り値: 配置済みクラスタの list
    """
    order = sorted(group, key=lambda c: (c["src"][2] - c["src"][0]) * (c["src"][3] - c["src"][1]))
    placed = []
    for c in order:
        obs = np.concatenate([obstacles] + [p["dst"][None] for p in placed])
        dst, s, status, reason = place_cluster(c["src"], edge_scale, obs, img_w, img_h,
                                               margin, n_search, n_bisect)
        placed.append(make_cluster(c["members"], c["src"], dst, s, edge_scale, status, reason))
    return placed


def resolve_overlaps(clusters, obstacles, margin):
    """
    dst が重なったクラスタの組を見つけ、統合するか、統合せずに順番に置くかを決める。
    統合した外接矩形が保護対象（obstacles）に当たる場合は、統合しても拡大できないので統合しない。

    戻り値: (統合するクラスタの組の list, 順番に置くクラスタの組の list)
            どちらも空なら重なりはない
    """
    dsts = np.stack([c["dst"] for c in clusters])
    adj = pairwise_overlap(dsts, dsts, margin)
    n_comp, comp = connected_components(adj.astype(np.int8), directed=False)
    to_merge, to_sequence = [], []
    for k in range(n_comp):
        group = [c for c, g in zip(clusters, comp) if g == k]
        if len(group) == 1:
            continue
        merged_src = union_box(np.stack([c["src"] for c in group]))
        if pairwise_overlap(merged_src[None], obstacles, margin).any():
            to_sequence.append(group)
        else:
            to_merge.append(group)
    return to_merge, to_sequence


def compute_oracle_layout(target_boxes, protected_boxes, img_w, img_h, edge_scale,
                          merge_gap=-1.0, margin=1.0, n_search=9, n_bisect=10,
                          max_iter=200):
    """
    拡大対象ボックスをクラスタにまとめ、各クラスタの src・dst・倍率を決める。

    target_boxes   : (N, 4) 拡大対象（小物体）
    protected_boxes: (P, 4) 上書きしてはいけない領域（中・大物体、ignored 領域など）
    edge_scale     : 辺の目標倍率（= sqrt(面積比)）
    merge_gap      : 最初にまとめる距離[px]。負なら最初はまとめない（既定）
    margin         : dst と他の領域の間に最低限空けるすき間[px]

    処理の流れ:
      1. 保護対象に接している小物体を取り除き、倍率 1 のクラスタにする（拡大しない）
      2. 残りを merge_gap でまとめ、各クラスタを配置する（place_cluster）
      3. 配置後の dst 同士が重なったら、
         - 統合しても保護対象に当たらない組 → 統合して 2 に戻る
         - 統合すると保護対象に当たる組 → 統合せず小さい順に置いて確定し、以降は障害物にする
         （どちらでも未確定のクラスタが減るので必ず終わる）

    戻り値: クラスタの list。各要素は dict
      members: 対象ボックスの番号（target_boxes の添字）
      src, dst: [x0, y0, x1, y1]
      scale: 実際の辺の倍率, scale_target: 目標の辺の倍率
      status: "full" / "reduced" / "blocked", reason: 拡大できなかった理由
    """
    target_boxes = np.asarray(target_boxes, dtype=np.float64).reshape(-1, 4)
    protected_boxes = np.asarray(protected_boxes, dtype=np.float64).reshape(-1, 4)
    if len(target_boxes) == 0:
        return []
    if edge_scale <= 1.0 + 1e-12:
        # 倍率 1 なら何も変えない（全物体が目標どおり）
        return [make_cluster([i], b, b, 1.0, edge_scale, "full", "none")
                for i, b in enumerate(target_boxes)]

    # 1. 接している物体は拡大せず、以降は保護対象（障害物）として扱う
    touch_reason = split_touching_targets(target_boxes, protected_boxes, margin)
    fixed_idx = np.where(touch_reason != "none")[0]
    done = [make_cluster([i], target_boxes[i], target_boxes[i], 1.0, edge_scale,
                         "blocked", touch_reason[i]) for i in fixed_idx]
    obstacles = np.concatenate([protected_boxes, target_boxes[fixed_idx]])

    # 2. 残りの物体を最初のグループに分ける
    idx = np.where(touch_reason == "none")[0]
    labels = group_boxes_by_gap(target_boxes[idx], merge_gap)
    groups = [idx[labels == k].tolist() for k in np.unique(labels)]

    # 3. 配置と、重なりの解消を繰り返す
    for _ in range(max_iter):
        if not groups:
            break
        clusters = place_all_clusters(target_boxes, np.concatenate([np.array(g) for g in groups]),
                                      np.concatenate([[k] * len(g) for k, g in enumerate(groups)]),
                                      obstacles, img_w, img_h, edge_scale, margin, n_search, n_bisect)
        to_merge, to_sequence = resolve_overlaps(clusters, obstacles, margin)
        if not to_merge and not to_sequence:
            return done + clusters
        # 順番に置く組は確定させ、その dst を障害物に加える
        in_group = {id(c) for grp in to_merge + to_sequence for c in grp}
        for grp in to_sequence:
            placed = place_sequentially(grp, obstacles, img_w, img_h, edge_scale,
                                        margin, n_search, n_bisect)
            done += placed
            obstacles = np.concatenate([obstacles] + [p["dst"][None] for p in placed])
        # 統合する組はメンバーをまとめ、重なりのないクラスタはそのまま次へ
        groups = [sum((c["members"] for c in grp), []) for grp in to_merge]
        groups += [c["members"] for c in clusters if id(c) not in in_group]

    # 繰り返しの上限に達したら、残りを統合せず順番に置いて確定する（通常は起きない）
    rest = [{"members": g, "src": union_box(target_boxes[g])} for g in groups]
    return done + place_sequentially(rest, obstacles, img_w, img_h, edge_scale,
                                     margin, n_search, n_bisect)



# ---------------------------------------------------------------------------
# 動作確認用の合成画像（layout / transform / mesh_warp の確認で共通に使う）
# ---------------------------------------------------------------------------
def make_test_scene(rng, img_w=640, img_h=480):
    """背景がノイズ、小物体が単色の矩形、保護物体が大きい矩形の合成画像を作る。"""
    img = rng.integers(60, 120, size=(img_h, img_w, 3), dtype=np.uint8)
    protected = np.array([[300, 200, 420, 300]], dtype=np.float64)   # 大物体
    targets = np.array([
        [100, 100, 120, 118],   # 単独
        [130, 100, 150, 120],   # 上と 10px 差 → 拡大後に重なれば統合
        [400, 120, 425, 140],   # 保護物体の近く → ずらすか倍率を下げる
        [2, 400, 30, 428],      # 左下の端 → 内側へずらす
        [290, 210, 298, 230],   # 保護物体に 2px → 位置をずらして拡大
        [500, 400, 530, 430],   # 単独
        [420, 250, 440, 270],   # 保護物体に接する → 拡大しない（touching_object）
        [440, 255, 455, 270],   # 上に接する → 拡大しない（touching_blocked_object）
    ], dtype=np.float64)
    colors = rng.integers(150, 256, size=(len(targets), 3))
    for b, col in zip(targets, colors):
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]) - 1, int(b[3]) - 1),
                      tuple(int(v) for v in col), thickness=-1)
    p = protected[0]
    cv2.rectangle(img, (int(p[0]), int(p[1])), (int(p[2]) - 1, int(p[3]) - 1),
                  (255, 0, 0), thickness=-1)
    return img, targets, protected, colors




if __name__ == "__main__":
    import math

    from oracle.transform import check_layout

    rng = np.random.default_rng(0)
    edge_scale = math.sqrt(2.0)
    margin = 1.0

    # --- 合成画像の配置が仕様どおりか ---
    img, targets, protected, _ = make_test_scene(rng)
    h, w = img.shape[:2]
    clusters = compute_oracle_layout(targets, protected, w, h, edge_scale, margin=margin)
    check_layout(targets, protected, clusters, edge_scale, margin, w, h)
    reason_of = {m: c["reason"] for c in clusters for m in c["members"]}
    assert reason_of[6] == "touching_object" and reason_of[7] == "touching_blocked_object"
    for i, c in enumerate(clusters):
        print(f"cluster {i}: members={c['members']} status={c['status']} reason={c['reason']} "
              f"area_ratio={c['scale'] ** 2:.3f} src={np.round(c['src'], 1)} dst={np.round(c['dst'], 1)}")

    # --- 密集した場面で、最初にまとめる距離による違い（連鎖）を見る ---
    dense = np.array([[gx, gy, gx + 12, gy + 12]
                      for gy in range(40, 440, 22) for gx in range(40, 600, 22)], dtype=np.float64)
    for gap in [15.0, -1.0]:
        cl = compute_oracle_layout(dense, np.zeros((0, 4)), 640, 480, edge_scale,
                                   merge_gap=gap, margin=margin)
        ratios = [c["scale"] ** 2 for c in cl for _ in c["members"]]
        print(f"dense test merge_gap={gap}: clusters={len(cl)} "
              f"max_members={max(len(c['members']) for c in cl)} mean_area_ratio={np.mean(ratios):.3f}")
    print("all checks passed")