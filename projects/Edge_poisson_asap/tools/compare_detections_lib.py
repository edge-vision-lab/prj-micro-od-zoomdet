#!/usr/bin/env python3
"""
compare_detections_lib.py
複数の手法の検出結果を「同じ正解物体どうし」で比べるための計算部分．
（表の表示・保存・コマンドライン引数は compare_detections.py）

  - load_gt            : 元画像の座標の正解（COCO 形式 json）を物体のリストにする
  - find_pred_json     : 評価結果のフォルダから，検出結果の json を探す
  - load_predictions   : 検出結果（mmdet の *.bbox.json）を画像・クラスごとにまとめる
  - match_objects      : 正解物体ごとに，対応する検出（スコアと IoU）を1つ決める

【変更】json の読み込み・画像ごとのまとめ・サイズ区分・IoU は，自作をやめて
        既存の eval_common.py の関数（load_json, group_by_image, size_label, iou_matrix）を使う．
        拡大率の計算はやめた（calc_magnification.py で出せるため）．

置き場所: projects/Edge_poisson_asap/tools/compare_detections_lib.py（eval_common.py と同じ場所）
動作確認（小さな人工データで確かめる）: python projects/Edge_poisson_asap/tools/compare_detections_lib.py
"""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from eval_common import group_by_image, iou_matrix, load_json, size_label

SIZE_NAMES = ("small", "medium", "large")


# =====================================================================
# 読み込み
# =====================================================================

def load_gt(gt_path):
    """
    元画像の座標の正解を読み，物体1個を1つの dict にしたリストを返す．
    iscrowd=1 と，幅か高さが 0 以下の枠は除く．
    Returns: (物体のリスト, 正解にある画像 id の集合)
    """
    coco = load_json(gt_path)
    images = {im["id"]: im for im in coco["images"]}
    categories = {c["id"]: c["name"] for c in coco["categories"]}

    objects = []
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        if ann.get("iscrowd", 0) == 1 or w <= 0 or h <= 0:
            continue
        im = images[ann["image_id"]]
        objects.append({
            "ann_id": ann["id"],
            "image_id": ann["image_id"],
            "file_name": im["file_name"],
            "category_id": ann["category_id"],
            "category": categories[ann["category_id"]],
            # サイズ区分は COCO の評価と同じく area を使う（無ければ枠の面積）
            "size": size_label(ann.get("area", w * h)),
            "x": x, "y": y, "w": w, "h": h,
            "hit": {},   # 手法名 -> (スコア, IoU)．対応する検出が無い手法は入らない
        })
    return objects, set(images)


# 元座標の検出結果のファイル名（前にあるものを優先する）
#   pred_orig.json    : eval_deformed_orig_sizes.py --save-pred-dir が保存（非一様縮小だけ）
#   results.bbox.json : tools/test.py が保存（一様縮小はこちらだけ）
# 変更: pred_orig.json を優先する．draw_compare_detections.py が変形後座標の枠（pred_deformed.json）と
#       1対1に対応する pred_orig.json を使うので，表と画像で同じ検出結果を見るため
ORIG_PRED_NAMES = ("pred_orig.json", "results.bbox.json")


def find_pred_json(path, names):
    """
    （変更: 追加）検出結果の json の場所を決めて返す．
    path がファイルならそのまま返す．フォルダなら，その直下と，その下の deformed_eval/ から names の順に探す．
    """
    path = Path(path)
    if path.is_file():
        return path
    folders = (path, path / "deformed_eval")
    for name in names:
        for folder in folders:
            if (folder / name).is_file():
                return folder / name
    raise FileNotFoundError(f"{' / '.join(names)} が見つかりません．探した場所: {', '.join(map(str, folders))}")


def load_predictions(pred_path, image_ids):
    """
    検出結果（results.bbox.json または save_preds の pred_orig.json．元画像の座標）を読み，
    {画像id: 検出のリスト} を返す．
    """
    # tools/test.py --out の pkl は，非一様縮小では変形後の座標のままなので，間違えて使わないよう止める
    if str(pred_path).endswith(".pkl"):
        raise ValueError(f"pkl は使えません（非一様縮小では変形後の座標のため）．results.bbox.json を渡してください: {pred_path}")
    preds = group_by_image(load_json(pred_path))
    # 正解に無い画像があれば，別のデータセットや分割を渡しているので止める
    unknown = set(preds) - image_ids
    if unknown:
        raise ValueError(
            f"正解に無い画像 id が {len(unknown)} 件あります．正解と検出結果の組み合わせを確認してください: {pred_path}"
        )
    return preds


# =====================================================================
# 正解と検出の対応付け
# =====================================================================

def match_objects(objects, preds, method, iou_thr=0.5):
    """
    正解物体ごとに対応する検出を1つ決め，objects[i]["hit"][method] = (スコア, IoU) を書き込む．

    COCO の評価と同じ考え方で，同じ画像・同じクラスの中で，スコアの高い検出から順に，
    まだ相手のいない正解のうち IoU が最大のもの（iou_thr 以上）に割り当てる．
    スコアの高い順に決めるので，低いスコアの検出が高いスコアの対応を変えることはない．
    そのため，ここではスコアで切らず，後から好きな閾値で「検出できた」を判定できる．
    相手が決まった検出には det["matched_ann_id"]（正解物体の id）を付ける．無い検出は間違い（位置ずれ・クラス違い・誤検出・重複）．
    """
    groups = defaultdict(list)   # (画像id, クラスid) -> 正解物体のリスト
    for obj in objects:
        groups[(obj["image_id"], obj["category_id"])].append(obj)

    for (image_id, category_id), objs in groups.items():
        # 同じ画像・同じクラスの検出を，スコアの高い順に並べる
        dets = [p for p in preds.get(image_id, []) if p["category_id"] == category_id]
        dets.sort(key=lambda p: -p["score"])
        if not dets:
            continue
        ious = iou_matrix([p["bbox"] for p in dets],
                          [[o["x"], o["y"], o["w"], o["h"]] for o in objs])   # (検出の数, 正解の数)
        used = np.zeros(len(objs), dtype=bool)   # すでに相手が決まった正解
        for det, det_ious in zip(dets, ious):
            cand = np.where(used, -1.0, det_ious)
            g = int(np.argmax(cand))
            if cand[g] >= iou_thr:
                used[g] = True
                objs[g]["hit"][method] = (float(det["score"]), float(cand[g]))
                det["matched_ann_id"] = objs[g]["ann_id"]   # 変更: 検出の側にも相手を残す（描画で正解・間違いを分けるため）
            if used.all():
                break


def is_detected(obj, method, score_thr):
    """その手法で「検出できた」か（対応する検出があり，スコアが閾値以上）"""
    hit = obj["hit"].get(method)
    return hit is not None and hit[0] >= score_thr


# =====================================================================
# 動作確認
# =====================================================================
if __name__ == "__main__":
    import os
    import tempfile

    # 画像1枚に物体3個
    gt = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 1600, "height": 1600}],
        "categories": [{"id": 1, "name": "person"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "area": 400},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [100, 100, 20, 20], "area": 400},
            {"id": 3, "image_id": 1, "category_id": 1, "bbox": [500, 500, 200, 200], "area": 40000},
        ],
    }
    # 物体1は正しく検出（重複あり），物体2は位置が外れ，物体3は低いスコアで検出
    pred = [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "score": 0.9},
        {"image_id": 1, "category_id": 1, "bbox": [1, 0, 20, 20], "score": 0.8},
        {"image_id": 1, "category_id": 1, "bbox": [115, 115, 20, 20], "score": 0.7},
        {"image_id": 1, "category_id": 1, "bbox": [500, 500, 200, 200], "score": 0.1},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        paths = {}
        for name, data in (("gt", gt), ("pred", pred)):
            paths[name] = os.path.join(tmp, name + ".json")
            with open(paths[name], "w", encoding="utf-8") as f:
                json.dump(data, f)
        objs, img_ids = load_gt(paths["gt"])
        match_objects(objs, load_predictions(paths["pred"], img_ids), "A")

    assert [o["size"] for o in objs] == ["small", "small", "large"]
    assert [is_detected(o, "A", 0.3) for o in objs] == [True, False, False]
    assert [is_detected(o, "A", 0.05) for o in objs] == [True, False, True]
    assert objs[0]["hit"]["A"][0] == 0.9   # 重複した検出のうち，スコアの高い方が残る
    print("動作確認 OK")