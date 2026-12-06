"""
oracle/annotations.py

COCO 形式の注釈に関する規則。
  - 拡大対象（小物体）と保護対象（中・大物体、ignored 領域）への振り分け
  - 変形後の座標への注釈の変換（area は元の値のまま残す）
  - transforms.json に書くクラスタの記録、objects.csv に書く物体ごとの行

小物体の判定は COCO 評価と同じく area フィールド（なければ w*h）で、area <= small_thr^2。
ignored 領域は iscrowd=1 / ignore=1 / 指定カテゴリのいずれか
（visdrone2coco.py の --ignore-mode crowd は iscrowd=1, ignore=1 で残す）。

クラスタ（グループ）の members は「メンバーの注釈の並び member_anns」での添字。
  - ずらさない方式（layout.py）    : member_anns = 小物体の注釈だけ
  - ずらす方式（shift_layout.py）  : member_anns = 小物体の注釈 + 保護対象の注釈
どちらも先頭の n_targets 個が小物体。

動作確認: プロジェクトの直下で  python -m oracle.annotations

前回からの変更点:
  - classify_annotations が保護対象の注釈（protected_anns）も返すようにした
    （ずらす方式では中・大物体も動くので、その注釈も変換する必要があるため）
  - transform_annotations / clusters_to_record / object_rows の target_anns を member_anns に変え、
    小物体以外のメンバーも扱えるようにした
  - object_rows に、グループ内の小物体以外の数（n_nonsmall_in_group）を追加
  - clusters_to_record に、ずらす方式のときは物体ごとの移動後の枠（parts）を記録するようにした
"""

import copy

import numpy as np

from oracle.transform import forward_transform_box, is_changed


# ---------------------------------------------------------------------------
# 注釈の振り分け
# ---------------------------------------------------------------------------
def coco_to_xyxy(bbox, img_w, img_h):
    """COCO の [x, y, w, h] を画像内に切り詰めた [x0, y0, x1, y1] にする。"""
    x, y, w, h = bbox
    return np.array([max(x, 0.0), max(y, 0.0), min(x + w, img_w), min(y + h, img_h)],
                    dtype=np.float64)


def is_ignore_annotation(ann, protect_cat_ids):
    """ignored 領域かどうか（iscrowd / ignore フラグ / 指定カテゴリ）。拡大対象にせず保護する。"""
    return (ann.get("iscrowd", 0) == 1 or ann.get("ignore", 0) == 1
            or ann["category_id"] in protect_cat_ids)


def classify_annotations(anns, img_w, img_h, small_thr, protect_cat_ids):
    """
    注釈を「拡大対象（小物体）」と「保護対象（それ以外）」に分ける。
    画像外・大きさ 0 のボックスはどちらにも入れない（動かさない）。

    戻り値: (target_anns, target_boxes, protected_anns, protected_boxes)
    """
    target_anns, target_boxes, protected_anns, protected_boxes = [], [], [], []
    for ann in anns:
        box = coco_to_xyxy(ann["bbox"], img_w, img_h)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        area = ann.get("area", ann["bbox"][2] * ann["bbox"][3])
        if not is_ignore_annotation(ann, protect_cat_ids) and area <= small_thr ** 2:
            target_anns.append(ann)
            target_boxes.append(box)
        else:
            protected_anns.append(ann)
            protected_boxes.append(box)
    return (target_anns, np.array(target_boxes).reshape(-1, 4),
            protected_anns, np.array(protected_boxes).reshape(-1, 4))


# ---------------------------------------------------------------------------
# 注釈の変換
# ---------------------------------------------------------------------------
def transform_segmentation(seg, cluster):
    """多角形のセグメンテーションをクラスタの相似変換で移す（RLE などはそのまま返す）。"""
    if not isinstance(seg, list):
        return seg
    new_seg = []
    for poly in seg:
        pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        # 点を 0 幅のボックスとみなして forward_transform_box で移す
        moved = [forward_transform_box([x, y, x, y], cluster)[:2] for x, y in pts]
        new_seg.append(np.asarray(moved).ravel().tolist())
    return new_seg


def transform_annotations(anns, member_anns, clusters, drop_ignored, protect_cat_ids):
    """
    画像 1 枚ぶんの注釈を変形後の座標に直す。
    変形・移動したクラスタのメンバーは bbox を相似変換し、それ以外はそのまま（近似なし）。
    area は元の値のまま残し、元の bbox は orig_bbox に残す。
    drop_ignored が True なら ignored 領域の注釈は出力しない。
    """
    ann_to_cluster = {}
    for c in clusters:
        if is_changed(c):
            for m in c["members"]:
                ann_to_cluster[member_anns[m]["id"]] = c

    new_anns = []
    for ann in anns:
        if drop_ignored and is_ignore_annotation(ann, protect_cat_ids):
            continue
        new = copy.deepcopy(ann)
        new["orig_bbox"] = list(ann["bbox"])
        c = ann_to_cluster.get(ann["id"])
        if c is not None:
            x, y, w, h = ann["bbox"]
            nb = forward_transform_box([x, y, x + w, y + h], c)
            new["bbox"] = [float(nb[0]), float(nb[1]), float(nb[2] - nb[0]), float(nb[3] - nb[1])]
            if "segmentation" in new:
                new["segmentation"] = transform_segmentation(new["segmentation"], c)
        new_anns.append(new)
    return new_anns


def clusters_to_record(clusters, member_anns):
    """transforms.json に書くため、変形・移動したクラスタだけを json にできる形にする。"""
    rec = []
    for c in clusters:
        if not is_changed(c):
            continue
        item = {"src": [float(v) for v in c["src"]],
                "dst": [float(v) for v in c["dst"]],
                "scale": c["scale"],
                "members": [member_anns[m]["id"] for m in c["members"]]}
        if "boxes" in c:
            # ずらす方式: グループの外接矩形に別の物体が入り込むことがあるので、
            # 検出を元に戻すときは物体ごとの移動後の枠（parts）で探す
            item["parts"] = [[float(v) for v in forward_transform_box(b, c)] for b in c["boxes"]]
        rec.append(item)
    return rec


def object_rows(img_id, member_anns, clusters, n_targets):
    """objects.csv に書く、小物体 1 個ずつの行（達成した面積比・状態・理由・グループの構成）。"""
    rows = []
    for c in clusters:
        n_nonsmall = sum(1 for m in c["members"] if m >= n_targets)
        for m in c["members"]:
            if m >= n_targets:
                continue   # 小物体以外の行は作らない
            ann = member_anns[m]
            rows.append({"image_id": img_id, "ann_id": ann["id"],
                         "category_id": ann["category_id"],
                         "area": ann.get("area", ann["bbox"][2] * ann["bbox"][3]),
                         "achieved_area_ratio": round(c["scale"] ** 2, 6),
                         "status": c["status"], "reason": c["reason"],
                         "cluster_size": len(c["members"]),
                         "n_nonsmall_in_group": n_nonsmall})
    return rows


def count_nonsmall_enlarged(clusters, n_targets):
    """小物体と重なっていたために一緒に拡大された、小物体以外の物体の数。"""
    return sum(1 for c in clusters if c["scale"] > 1.0 + 1e-9
               for m in c["members"] if m >= n_targets)


if __name__ == "__main__":
    from oracle.layout import compute_oracle_layout
    from oracle.shift_layout import compute_shift_layout

    # 小物体 2 個（近くに並ぶ）・中物体 1 個・ignored 領域 1 個・中物体と重なる小物体 1 個
    anns = [
        {"id": 1, "category_id": 1, "bbox": [100, 100, 20, 20], "area": 400, "iscrowd": 0},
        {"id": 2, "category_id": 1, "bbox": [125, 100, 20, 20], "area": 400, "iscrowd": 0},
        {"id": 3, "category_id": 2, "bbox": [300, 300, 60, 60], "area": 3600, "iscrowd": 0},
        {"id": 4, "category_id": 1, "bbox": [500, 50, 40, 40], "area": 1600, "iscrowd": 1, "ignore": 1},
        {"id": 5, "category_id": 1, "bbox": [290, 310, 15, 15], "area": 225, "iscrowd": 0},
    ]
    t_anns, t_boxes, p_anns, p_boxes = classify_annotations(anns, 640, 480, 32, set())
    assert [a["id"] for a in t_anns] == [1, 2, 5] and [a["id"] for a in p_anns] == [3, 4]

    # ずらさない方式: メンバーは小物体だけ
    clusters = compute_oracle_layout(t_boxes, p_boxes, 640, 480, 2.0 ** 0.5)
    new_anns = transform_annotations(anns, t_anns, clusters, True, set())
    assert [a["id"] for a in new_anns] == [1, 2, 3, 5]            # ignored 領域は出力しない
    assert all(a["area"] == o["area"] for a in new_anns for o in anns if o["id"] == a["id"])

    # ずらす方式: メンバーは小物体 + 保護対象。中物体 3 は小物体 5 と重なるので一緒に拡大される
    members = t_anns + p_anns
    groups = compute_shift_layout(t_boxes, p_boxes, 640, 480, 2.0 ** 0.5)
    for g in groups:                       # 解かずに確認するため、ずらす量 0 で dst を入れる
        g["t"] = np.zeros(2)
        s, c = g["scale"], g["center"]
        g["dst"] = np.concatenate([s * (g["src"][:2] - c) + c, s * (g["src"][2:] - c) + c])
    new_anns = transform_annotations(anns, members, groups, True, set())
    by_id = {a["id"]: a for a in new_anns}
    assert abs(by_id[3]["bbox"][2] * by_id[3]["bbox"][3] - 2 * 3600) < 1e-6   # 中物体も面積 2 倍
    assert count_nonsmall_enlarged(groups, len(t_anns)) == 1
    print(object_rows(1, members, groups, len(t_anns)))
    print("all checks passed")