"""
oracle/shift_layout.py

「物体をずらす方式」の配置の規則（どの物体をまとめ、何倍にし、どこを固定するか）。
位置（ずらす量）は決めない。ずらす量は shift_warp.py で連立方程式を解いて決める。

規則:
  - すべての物体（小物体・中・大物体・ignored 領域）のうち、ボックスが重なっているもの同士を
    1 つのまとまり（グループ）にする（連鎖も含める）。重なっている物体は一緒に動かすしかないため。
  - 小物体を 1 つでも含むグループは目標倍率 s で拡大する（重なっている中・大物体も一緒に拡大する）。
    小物体を含まないグループは倍率 1（大きさは変えない）。
  - どのグループも相似変換（倍率は上の規則で固定、位置は自由）で動く。
  - 画像の端に接するグループは、その端に貼り付けたまま動かす（外周は固定なので、外へ出さない）。
    左右（または上下）の両方の端に接するグループと、拡大すると画像より大きくなるグループは拡大しない。

拡大できなかった理由（reason）:
  "spans_image"     : 左右（または上下）の両端に接していて、端に貼り付けたまま拡大できない
  "image_too_small" : 拡大すると画像より大きくなる
  "none"            : 目標倍率どおり

出力するグループの dict（layout.py のクラスタと同じキーを持ち、transform.py の関数がそのまま使える）:
  members : 物体の番号（target_boxes の後ろに protected_boxes を続けた並びでの添字）
  boxes   : メンバーのボックス (k, 4)
  src     : メンバー全体の外接矩形
  center  : 相似変換の中心（src の中心）
  scale, scale_target, status, reason
  n_small : メンバーのうち小物体の数
  anchor  : {"x": None / "low" / "high", "y": ...}  端に貼り付ける向き
  dst     : 解いたあとに shift_warp.py が入れる（それまでは None）

動作確認: プロジェクトの直下で  python -m oracle.shift_layout
"""

import numpy as np
from scipy.sparse.csgraph import connected_components

from oracle.layout import pairwise_overlap, union_box

# 画像の端に「接している」とみなす距離[px]
EDGE_EPS = 1e-6


def group_overlapping_objects(boxes):
    """ボックスが重なっている物体同士を同じグループにする（接しているだけは別）。"""
    n = len(boxes)
    if n == 0:
        return np.zeros(0, dtype=int)
    adj = pairwise_overlap(boxes, boxes, margin=0.0)
    _, labels = connected_components(adj.astype(np.int8), directed=False)
    return labels


def edge_anchor(lo, hi, size):
    """1 軸ぶんの貼り付け方。端に接していなければ None、両端なら "both"。"""
    at_low, at_high = lo <= EDGE_EPS, hi >= size - EDGE_EPS
    if at_low and at_high:
        return "both"
    if at_low:
        return "low"
    if at_high:
        return "high"
    return None


def decide_scale(src, n_small, edge_scale, img_w, img_h, anchor):
    """グループの倍率と、拡大しない場合の理由を決める。"""
    if n_small == 0 or edge_scale <= 1.0 + 1e-12:
        return 1.0, "full", "none"
    if "both" in anchor.values():
        return 1.0, "blocked", "spans_image"
    if edge_scale * (src[2] - src[0]) > img_w or edge_scale * (src[3] - src[1]) > img_h:
        return 1.0, "blocked", "image_too_small"
    return float(edge_scale), "full", "none"


def fixed_translation(group, axis, img_size):
    """
    端に貼り付けるグループの、その軸のずらす量（固定値）を返す。貼り付けないなら None。
    相似変換 x' = s (x - c) + c + t で、端の座標がそのまま残るように t を決める。
    """
    a = group["anchor"][axis]
    k = 0 if axis == "x" else 1
    s, c = group["scale"], group["center"][k]
    if a == "low":
        edge = group["src"][k]                 # 左（上）端
    elif a == "high":
        edge = group["src"][k + 2]             # 右（下）端
    elif a == "both":
        return 0.0                              # 倍率 1 で動かさない
    else:
        return None
    return edge - s * (edge - c) - c


def compute_shift_layout(target_boxes, protected_boxes, img_w, img_h, edge_scale):
    """
    物体をグループに分け、各グループの倍率と端への貼り付け方を決める。

    target_boxes   : (N, 4) 小物体
    protected_boxes: (P, 4) 中・大物体と ignored 領域
    戻り値: グループの list（説明はファイル先頭）
    """
    target_boxes = np.asarray(target_boxes, dtype=np.float64).reshape(-1, 4)
    protected_boxes = np.asarray(protected_boxes, dtype=np.float64).reshape(-1, 4)
    all_boxes = np.concatenate([target_boxes, protected_boxes])
    n_target = len(target_boxes)
    labels = group_overlapping_objects(all_boxes)

    groups = []
    for k in np.unique(labels):
        members = np.where(labels == k)[0]
        src = union_box(all_boxes[members])
        anchor = {"x": edge_anchor(src[0], src[2], img_w), "y": edge_anchor(src[1], src[3], img_h)}
        n_small = int((members < n_target).sum())
        scale, status, reason = decide_scale(src, n_small, edge_scale, img_w, img_h, anchor)
        g = {"members": members.tolist(), "boxes": all_boxes[members], "src": src,
             "center": 0.5 * (src[:2] + src[2:]), "scale": scale,
             "scale_target": float(edge_scale), "status": status, "reason": reason,
             "n_small": n_small, "anchor": anchor, "dst": None}
        g["t_fixed"] = {"x": fixed_translation(g, "x", img_w), "y": fixed_translation(g, "y", img_h)}
        groups.append(g)
    return groups


if __name__ == "__main__":
    # 小物体 3 個が横に接して並び、そのうち 1 個が中物体と重なり、1 個が左端に接する場面
    targets = np.array([[0, 10, 20, 30],      # 左端に接する
                        [20, 10, 40, 30],     # 上と接する（重なりはない）→ 別グループ
                        [60, 10, 80, 30]],    # 中物体と重なる
                       dtype=np.float64)
    protected = np.array([[75, 0, 140, 60],   # 中物体（小物体 2 と重なる）→ 一緒に拡大
                          [200, 0, 260, 40]], # 中物体（何とも重ならない）→ 倍率 1
                         dtype=np.float64)
    groups = compute_shift_layout(targets, protected, 300, 200, 2 ** 0.5)
    for g in groups:
        print(g["members"], g["scale"], g["anchor"], g["t_fixed"], g["reason"])
    by_member = {m: g for g in groups for m in g["members"]}
    assert by_member[0] is not by_member[1]                         # 接しているだけなら別
    assert by_member[2] is by_member[3] and by_member[3]["scale"] > 1   # 重なる中物体も拡大
    assert by_member[4]["scale"] == 1.0                             # 小物体を含まないなら倍率 1
    assert by_member[0]["anchor"]["x"] == "low"
    # 端に貼り付けたグループは、拡大後も左端が 0 のまま
    g = by_member[0]
    x0_new = g["scale"] * (g["src"][0] - g["center"][0]) + g["center"][0] + g["t_fixed"]["x"]
    assert abs(x0_new) < 1e-9
    print("all checks passed")