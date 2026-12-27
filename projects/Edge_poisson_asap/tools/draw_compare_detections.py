#!/usr/bin/env python3
r"""
draw_compare_detections.py
2つの手法を選び，「片方だけが検出できた物体」がある画像について，違いを見るための画像を作る．
保存済みの検出結果から直接作る．推論はしない．
検出できたかどうかの判定は compare_detections.py と同じ関数を使う．

出力（--out-dir の下に，元画像の名前のフォルダを作って入れる）:
  {画像名}/orig_compare.png   : 元座標空間での比較．元画像を左右に並べ，左に手法A，右に手法Bの検出を描く
  {画像名}/warped_compare.png : 変形後座標空間での比較．検出器が見た画像を左右に並べる
  {画像名}/diff_objects.png   : 片方だけ検出できた物体の拡大図．1行が1物体で，左が手法A，右が手法B（最大 --max-diff 個）
  draw.log                    : 描いた画像と，片方だけ検出できた物体の一覧（追記）

枠の色（正解の上に検出器の枠を重ねる．検出器の枠は，スコアが --score-thr 以上のものだけ）:
  緑（太い線） = 正解（GT）．緑だけなら，検出器の枠が無い
  青（細い線） = 検出器の枠・正しい（元座標で，同じクラスの正解と IoU が --iou-thr 以上で対応したもの）
  赤（細い線） = 検出器の枠・間違い（位置ずれ・クラス違い・物体の無い所の誤検出・同じ物体への重複のどれか）
片方だけ検出できた物体には番号を付ける．番号は3枚の画像と draw.log で共通．
画像には全サイズの正解と検出を描く（--size は，どの物体の違いを調べるかだけに使う）．

diff_objects.png の見方:
  - 検出器が見た画像（非一様縮小後，または一様縮小後）から物体の周りを切り出し，画素が見えるように拡大したもの
  - 左右で同じ画素数の範囲を切り出すので，物体が大きく見える方が，検出器にも大きく見えている
  - 見出しは「手法: 結果, 物体の大きさ [px]」．IoU はどれも元座標での値
      OK IoU 0.72          = 検出できた
      low score 0.21       = 位置とクラスは合っているが，スコアが --score-thr より低い（枠は描かれない）
      shifted IoU 0.38     = 同じクラスの枠はあるが，位置がずれて IoU が足りない
      wrong class IoU 0.60 = 枠は重なっているが，クラスが違う
      no box               = 重なる枠が無い（見落とし）

【変更】正解を検出の可否で色分けするのをやめ，正解（緑）の上に検出器の枠（青・赤）を描くようにした．
【変更】--method には評価結果のフォルダを1つ渡すだけにした．次のファイルをフォルダの直下と deformed_eval/ から探す．
          --warp-dir を渡した手法   : pred_orig.json（元座標）と pred_deformed.json（変形後座標）
          渡さない手法（一様縮小）  : results.bbox.json
【変更】非一様縮小では，元座標の検出に results.bbox.json ではなく pred_orig.json を使うようにした．
        results.bbox.json は別に実行した推論の結果なので，pred_deformed.json と1対1に対応しない画像があったため．
        pred_orig.json と pred_deformed.json は，同じ推論の同じ検出を同じ順で保存したもの．

既存のコードから使っているもの:
  draw_detection.py        : add_title, hstack_cells（タイトル付け，横並べ）
  box_transform.py         : draw_gt（枠の描画）
  eval_common.py           : load_json, group_by_image, iou_matrix
  eval_deformed_orig_sizes.py: orig_det_areas（2つの検出結果が1対1に対応しているかの確認に使う）
  compare_detections.py    : parse_named_paths, Tee
  compare_detections_lib.py: find_pred_json, load_gt, load_predictions, match_objects, is_detected

置き場所: projects/Edge_poisson_asap/tools/draw_compare_detections.py
使い方の例（workspace/ で実行）:
  PYTHONPATH=projects/Edge_poisson_asap:$PYTHONPATH \
  python projects/Edge_poisson_asap/tools/draw_compare_detections.py \
      --gt data_ann/SeaDronesSee/my_val.json \
      --orig-img-dir data/SeaDronesSee/images/val \
      --method edge=work_dirs/yolox_tiny_sds/eval_poisson_asap_2-05_map1 \
               cgp=work_dirs/yolox_tiny_sds/eval_poisson_asap_2-05_cgp1 \
      --warp-dir edge=data_ann/SeaDronesSee_poisson_asap_2-05_map1/val \
                 cgp=data_ann/SeaDronesSee_poisson_asap_2-05_cgp1/val \
      --size small --limit 20 --max-diff 8 \
      --out-dir work_dirs/yolox_tiny_sds/compare_poisson_asap_2-05/images
  一様縮小と比べるときは，一様縮小の手法には --warp-dir を付けない
"""

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from compare_detections import Tee, parse_named_paths
from compare_detections_lib import (
    ORIG_PRED_NAMES,
    find_pred_json,
    is_detected,
    load_gt,
    load_predictions,
    match_objects,
)
from draw_detection import add_title, hstack_cells
from edge_poisson_asap.box_transform import draw_gt
from eval_common import group_by_image, iou_matrix, load_json
from eval_deformed_orig_sizes import orig_det_areas

# 全体の比較画像（orig_compare, warped_compare）の見た目
VIEW_SIDE = 1600   # 片側の画像の長辺 [px]

# 物体の拡大図（diff_objects）の見た目
CELL = 400         # 1マスの大きさ [px]
CROP_MIN = 48      # 切り出す範囲の最小の一辺 [px]（検出器が見た画像での画素数）
CROP_RATIO = 3     # 大きい物体では，物体の長い辺のこの倍率まで範囲を広げる

# 枠の色（BGR）と線の太さ．正解を太く，検出器の枠を細くして，ぴったり重なっても両方見えるようにする
COLOR_GT = (0, 255, 0)         # 緑: 正解
COLOR_CORRECT = (255, 0, 0)    # 青: 検出器の枠（正しい）
COLOR_WRONG = (0, 0, 255)      # 赤: 検出器の枠（間違い）
GT_THICKNESS, DET_THICKNESS = 1, 2
LEGEND = "green: GT / blue: detection (correct) / red: detection (wrong)"

# =====================================================================
# 検出の可否の判定と，描く画像の選び方
# =====================================================================

def set_detected(objects, pair, score_thr):
    """物体ごとに，2手法で検出できたかを detected = {手法名: bool} として付ける"""
    for o in objects:
        o["detected"] = {n: is_detected(o, n, score_thr) for n in pair}


def is_target(obj, pair, size):
    """調べる物体か（対象のサイズ区分で，片方の手法だけが検出できたもの）"""
    return size in ("all", obj["size"]) and obj["detected"][pair[0]] != obj["detected"][pair[1]]


def select_images(objects, pair, size, limit):
    """調べる物体がある画像を，その数が多い順に limit 枚選び，(画像id, その画像の全物体) で返す"""
    by_image = group_by_image(objects)
    counts = {i: sum(is_target(o, pair, size) for o in objs) for i, objs in by_image.items()}
    chosen = sorted((i for i in by_image if counts[i] > 0), key=lambda i: (-counts[i], i))
    print(f"片方だけ検出できた物体（{size}）がある画像: {len(chosen)} 枚（描くのは多い順に最大 {limit} 枚）")
    return [(i, by_image[i]) for i in chosen[:limit]]


# =====================================================================
# 描く検出の用意
# =====================================================================

def load_warped_preds(folder, image_ids):
    """
    非一様縮小の検出結果を読み，元座標の検出 {画像id: 検出のリスト} に，
    同じ検出の変形後座標での枠 det["view_bbox"] を付けて返す．
    pred_orig.json と pred_deformed.json は同じ推論の同じ検出を同じ順で保存したものなので，順番で対応させる．
    """
    deformed_path = find_pred_json(folder, ("pred_deformed.json",))
    orig_path = deformed_path.with_name("pred_orig.json")   # 必ず同じフォルダのものを組にする
    if not orig_path.is_file():
        raise FileNotFoundError(f"{orig_path} がありません．eval_deformed_orig_sizes.py を "
                                "--area-mode orig（既定）と --save-pred-dir 付きで実行すると保存されます")
    deformed = load_json(deformed_path)
    # 数・画像・クラス・スコアがすべて一致しなければ，この関数の中で止まる（戻り値の面積は使わない）
    orig_det_areas(deformed, load_json(orig_path))

    preds = load_predictions(orig_path, image_ids)
    deformed = group_by_image(deformed)
    for image_id, dets in preds.items():
        for det, warped in zip(dets, deformed[image_id]):
            det["view_bbox"] = warped["bbox"]
    print(f"  元座標: {orig_path}\n  変形後座標: {deformed_path}")
    return preds


# =====================================================================
# 手法ごとの画像と枠の用意
# =====================================================================

def load_warp_data(warp_dir):
    """変形後のデータの正解を読み，画像id → ファイル名，物体id → 枠 の対応にまとめる"""
    data = load_json(Path(warp_dir) / "annotations.json")
    return {
        "dir": Path(warp_dir),
        "files": {im["id"]: im["file_name"] for im in data["images"]},
        "boxes": {a["id"]: a["bbox"] for a in data["annotations"]},
    }


def orig_boxes(objs, scale=1.0):
    """元画像の座標の枠を scale 倍して {物体id: [x, y, w, h]} で返す"""
    return {o["ann_id"]: [o[k] * scale for k in ("x", "y", "w", "h")] for o in objs}


def load_view(image_id, objs, warp_data, orig_img, frame):
    """
    1つの手法について，検出器が見た画像と，その座標での枠 {物体id: [x, y, w, h]} を返す．
    warp_data が None なら一様縮小として，元画像を枠 frame に収まる大きさへ縮小する．
    変形後の画像が無ければ None
    """
    if warp_data is None:
        h, w = orig_img.shape[:2]
        scale = min(frame[0] / w, frame[1] / h)   # 縦横比を保って枠に収める倍率
        size = (int(round(w * scale)), int(round(h * scale)))
        return cv2.resize(orig_img, size, interpolation=cv2.INTER_LINEAR), orig_boxes(objs, scale)

    if image_id not in warp_data["files"]:
        return None
    img = cv2.imread(str(warp_data["dir"] / "images" / warp_data["files"][image_id]))
    if img is None:
        return None
    boxes = {o["ann_id"]: warp_data["boxes"][o["ann_id"]]
             for o in objs if o["ann_id"] in warp_data["boxes"]}
    return img, boxes


# =====================================================================
# 枠の描画
# =====================================================================

def draw_boxes(view, gt_boxes, dets, det_key, scale, x0=0.0, y0=0.0):
    """
    正解（緑）の上に検出器の枠（正しい=青，間違い=赤）を描く．
    det_key: 検出のどの座標の枠を使うか（"bbox"=元座標, "view_bbox"=検出器が見た画像の座標）
    枠は，左上 (x0, y0) を原点にして scale 倍した位置に描く
    """
    def to_ann(box):
        x, y, w, h = box
        return {"bbox": [(x - x0) * scale, (y - y0) * scale, w * scale, h * scale]}

    view = draw_gt(view, [to_ann(b) for b in gt_boxes], thickness=GT_THICKNESS, color=COLOR_GT)
    # 青が赤に隠れないよう，間違いを先に描く
    for color, correct in ((COLOR_WRONG, False), (COLOR_CORRECT, True)):
        anns = [to_ann(d[det_key]) for d in dets if ("matched_ann_id" in d) == correct]
        view = draw_gt(view, anns, thickness=DET_THICKNESS, color=color)
    return view


# =====================================================================
# 全体の比較画像（orig_compare, warped_compare）
# =====================================================================

def draw_number(img, number, box):
    """枠の左上に番号を白で書く（背景に埋もれないよう，黒で縁取る）"""
    pos = (max(int(box[0]), 0), max(int(box[1]) - 5, 18))   # 上端の物体でも文字が画像からはみ出さない位置
    cv2.putText(img, str(number), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, str(number), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def draw_panel(img, boxes, dets, det_key, numbers, name):
    """全体の比較画像の片側を作る（長辺を VIEW_SIDE にそろえる → 枠と番号を描く → 見出しを付ける）"""
    scale = VIEW_SIDE / max(img.shape[:2])
    # 縮小はエリア補間，拡大は検出器が見た画素がそのまま見えるように最近傍補間
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST
    view = cv2.resize(img, (int(round(img.shape[1] * scale)), int(round(img.shape[0] * scale))),
                      interpolation=interp)
    view = draw_boxes(view, boxes.values(), dets, det_key, scale)
    for ann_id, number in numbers.items():
        if ann_id in boxes:
            draw_number(view, number, [v * scale for v in boxes[ann_id]])
    n_correct = sum("matched_ann_id" in d for d in dets)
    title = f"{name}: GT {len(boxes)}, correct {n_correct}, wrong {len(dets) - n_correct}"
    return add_title(add_title(view, LEGEND), title)


def pad_to_height(img, height):
    """高さが足りない分を下に白で足す（丸めなどで2枚の高さが違っても横に並べられるように）"""
    return cv2.copyMakeBorder(img, 0, height - img.shape[0], 0, 0,
                              cv2.BORDER_CONSTANT, value=(255, 255, 255))


def make_compare(views, dets, det_key, numbers, pair):
    """手法A・Bの (画像, 正解の枠) に検出を重ね，左右に並べた比較画像を作る"""
    panels = [draw_panel(*views[n], dets[n], det_key, numbers, n) for n in pair]
    height = max(p.shape[0] for p in panels)
    return hstack_cells([pad_to_height(p, height) for p in panels])


# =====================================================================
# 片方だけ検出できた物体の拡大図（diff_objects）
# =====================================================================

def result_text(obj, name, dets):
    """その手法での結果を短い英語で返す（cv2 は日本語を描けないため）．意味はファイル冒頭の「見方」を参照"""
    hit = obj["hit"].get(name)   # (スコア, IoU)．対応する検出が無ければ None
    if obj["detected"][name]:
        return f"OK IoU {hit[1]:.2f}"
    if hit is not None:
        return f"low score {hit[0]:.2f}"
    # ほかの正解に対応していない検出のうち，この物体と最も重なるものを探す
    wrong = [d for d in dets if "matched_ann_id" not in d]
    if wrong:
        ious = iou_matrix([d["bbox"] for d in wrong], [[obj[k] for k in ("x", "y", "w", "h")]])[:, 0]
        best = int(np.argmax(ious))
        if ious[best] > 0:
            same = wrong[best]["category_id"] == obj["category_id"]
            return f"{'shifted' if same else 'wrong class'} IoU {ious[best]:.2f}"
    return "no box"


def crop_object(img, box, side, boxes, dets):
    """物体の中心の周り side x side 画素を切り出し，CELL x CELL に拡大して枠を描く（画像の外は灰色）"""
    x, y, w, h = box
    x0 = int(round(x + w / 2 - side / 2))   # 切り出す範囲の左上
    y0 = int(round(y + h / 2 - side / 2))
    padded = cv2.copyMakeBorder(img, side, side, side, side, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    crop = padded[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side]   # 周りに足した分だけずらす
    cell = cv2.resize(crop, (CELL, CELL), interpolation=cv2.INTER_NEAREST)
    # 周りの物体の枠も描く（範囲の外の枠は cv2 が自動で切り落とす）
    return draw_boxes(cell, boxes.values(), dets, "view_bbox", CELL / side, x0, y0)


def make_diff(views, dets, diff_objs, numbers, pair):
    """片方だけ検出できた物体を1行に1個ずつ，左に手法A，右に手法Bの拡大図を並べて1枚にする"""
    rows = []
    for o in diff_objs:
        boxes = {n: views[n][1].get(o["ann_id"]) for n in pair}
        if any(v is None for v in boxes.values()):
            print(f"    [拡大図なし] 変形後の正解に物体がありません: ann_id={o['ann_id']}")
            continue
        # 切り出す画素数を左右で同じにして，物体の見える大きさをそのまま比べられるようにする
        longest = max(max(v[2], v[3]) for v in boxes.values())
        side = int(max(CROP_MIN, np.ceil(longest * CROP_RATIO)))
        cells = []
        for n in pair:
            cell = crop_object(views[n][0], boxes[n], side, views[n][1], dets[n])
            text = f"{n}: {result_text(o, n, dets[n])}, {boxes[n][2]:.0f}x{boxes[n][3]:.0f}px"
            cells.append(add_title(add_title(cell, text), f"#{numbers[o['ann_id']]} {o['category']}"))
        row = hstack_cells(cells)
        if rows:
            rows.append(np.full((10, row.shape[1], 3), 255, np.uint8))   # 行の間の白い区切り
        rows.append(row)
    return np.vstack(rows) if rows else None


# =====================================================================
# 保存と表示
# =====================================================================

def save_png(path, img):
    """
    画像を PNG で保存する．
    cv2.imwrite は保存に失敗してもエラーを出さずに False を返すだけなので，
    PNG への変換だけを cv2 で行い，書き込みは Python で行う（容量不足や権限の問題なら，理由がエラーで出る）．
    """
    ok, data = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"PNG に変換できませんでした: {path}（画像の大きさ {img.shape}）")
    path.write_bytes(data.tobytes())


def print_only_one(diff_objs, dets, numbers, pair):
    """片方だけ検出できた物体を，手法ごとの結果と一緒に1行ずつ表示する（番号は画像と同じ）"""
    for o in diff_objs:
        results = " / ".join(f"{n}: {result_text(o, n, dets[n])}" for n in pair)
        print(f"    #{numbers[o['ann_id']]} ann_id={o['ann_id']} {o['category']}/{o['size']}  {results}")


# =====================================================================
# 本体
# =====================================================================

def parse_args():
    """コマンドライン引数を読む"""
    p = argparse.ArgumentParser(description="片方の手法だけ検出できた物体がある画像について，違いを見る画像を作る")
    p.add_argument("--gt", required=True, help="元画像の座標の正解（COCO 形式 json）")
    p.add_argument("--orig-img-dir", required=True, help="元画像のフォルダ")
    p.add_argument("--method", nargs=2, required=True, metavar="NAME=PATH",
                   help="手法名=評価結果のフォルダ（検出結果の json がある所）．比べる2つ．手法名は半角英数字")
    p.add_argument("--warp-dir", nargs="+", default=None, metavar="NAME=PATH",
                   help="手法名=変形後のデータセットのフォルダ．渡さない手法は一様縮小として描く")
    p.add_argument("--iou-thr", type=float, default=0.5, help="検出とみなす IoU の下限")
    p.add_argument("--score-thr", type=float, default=0.3, help="検出とみなすスコアの下限（これ未満の枠は描かない）")
    p.add_argument("--size", choices=["all", "small", "medium", "large"], default="all",
                   help="違いを調べる物体のサイズ区分（枠は全サイズ描く）")
    p.add_argument("--limit", type=int, default=20, help="対象にする元画像の最大枚数")
    p.add_argument("--max-diff", type=int, default=8, help="拡大図1枚に並べる物体の最大数")
    p.add_argument("--frame", type=int, nargs=2, default=[800, 800], metavar=("W", "H"),
                   help="一様縮小の枠の大きさ")
    p.add_argument("--out-dir", type=Path, required=True, help="画像とログの保存先")
    return p.parse_args()


def start_log(out_dir):
    """画面の表示とエラーを {out_dir}/draw.log にも書くようにする（追記）"""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(out_dir / "draw.log", "a", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    print("=" * 70)
    print(f"開始: {time.strftime('%Y-%m-%d %H:%M:%S')}（コンテナの時刻）")
    print(f"コマンド: python {' '.join(sys.argv)}")


def load_methods(args, method_paths, warp_dirs):
    """正解と，手法ごとの検出結果を読み，元座標で対応付けて (物体のリスト, {手法名: {画像id: 検出}}) を返す"""
    objects, image_ids = load_gt(args.gt)
    print(f"正解: {args.gt}（画像 {len(image_ids)} 枚，物体 {len(objects)} 個）")
    preds = {}
    for name, path in method_paths.items():
        print(f"検出結果 {name}:")
        if name in warp_dirs:
            preds[name] = load_warped_preds(path, image_ids)
        else:
            orig_path = find_pred_json(path, ORIG_PRED_NAMES)
            preds[name] = load_predictions(orig_path, image_ids)
            print(f"  元座標: {orig_path}")
        match_objects(objects, preds[name], name, args.iou_thr)
    return objects, preds


def prepare_dets(image_id, preds, warp_data, orig_img, args):
    """1枚の画像の，描く検出（スコアが閾値以上）を {手法名: 検出のリスト} で返す"""
    result = {}
    for name, by_image in preds.items():
        dets = [d for d in by_image.get(image_id, []) if d["score"] >= args.score_thr]
        if name not in warp_data:   # 一様縮小: 検出器が見た画像での枠は，元座標の枠を縮小の倍率だけ縮めたもの
            h, w = orig_img.shape[:2]
            scale = min(args.frame[0] / w, args.frame[1] / h)
            for d in dets:
                d["view_bbox"] = [v * scale for v in d["bbox"]]
        result[name] = dets
    return result


def process_image(image_id, objs, pair, warp_data, preds, args):
    """元画像1枚分の3種類の画像を作り，元画像の名前のフォルダに保存する"""
    file_name = objs[0]["file_name"]
    orig_img = cv2.imread(str(Path(args.orig_img_dir) / file_name))
    if orig_img is None:
        print(f"[スキップ] 元画像を読めません: {Path(args.orig_img_dir) / file_name}")
        return
    # 手法名 -> (検出器が見た画像, その座標での正解の枠)
    views = {n: load_view(image_id, objs, warp_data.get(n), orig_img, args.frame) for n in pair}
    missing = [n for n in pair if views[n] is None]
    if missing:
        print(f"[スキップ] 変形後の画像がありません（{missing}）: {file_name}")
        return
    dets = prepare_dets(image_id, preds, warp_data, orig_img, args)

    # 片方だけ検出できた物体に 1 から番号を付ける
    diff_objs = [o for o in objs if is_target(o, pair, args.size)]
    numbers = {o["ann_id"]: i for i, o in enumerate(diff_objs, 1)}

    name = Path(file_name).stem
    print(f"[{name}] 片方だけ検出 {len(diff_objs)} 個（拡大図に載せるのは最大 {args.max_diff} 個）")
    print_only_one(diff_objs, dets, numbers, pair)

    image_dir = args.out_dir / name
    image_dir.mkdir(exist_ok=True)
    orig_view = (orig_img, orig_boxes(objs))   # 元座標空間では，2手法とも同じ画像と正解の枠を使う
    save_png(image_dir / "orig_compare.png",
             make_compare({n: orig_view for n in pair}, dets, "bbox", numbers, pair))
    save_png(image_dir / "warped_compare.png", make_compare(views, dets, "view_bbox", numbers, pair))
    diff_img = make_diff(views, dets, diff_objs[:args.max_diff], numbers, pair)
    if diff_img is not None:
        save_png(image_dir / "diff_objects.png", diff_img)


def main():
    args = parse_args()
    method_paths = parse_named_paths(args.method, "--method")
    pair = list(method_paths)   # 比べる2つの手法名（左, 右の順）
    warp_dirs = parse_named_paths(args.warp_dir, "--warp-dir")
    unknown = [n for n in warp_dirs if n not in pair]   # 名前の打ち間違いで一様縮小扱いになるのを防ぐ
    if unknown:
        raise ValueError(f"--warp-dir の名前が --method にありません: {unknown}")
    if args.max_diff < 1:
        raise ValueError("--max-diff は 1 以上にしてください")

    start_log(args.out_dir)
    print(f"一様縮小として描く手法: {[n for n in pair if n not in warp_dirs] or 'なし'}")

    objects, preds = load_methods(args, method_paths, warp_dirs)
    set_detected(objects, pair, args.score_thr)
    warp_data = {n: load_warp_data(d) for n, d in warp_dirs.items()}

    for image_id, objs in select_images(objects, pair, args.size, args.limit):
        process_image(image_id, objs, pair, warp_data, preds, args)
    print(f"保存先: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()