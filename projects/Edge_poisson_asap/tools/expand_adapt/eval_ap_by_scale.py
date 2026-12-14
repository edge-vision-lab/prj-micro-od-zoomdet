"""
画像ごとの拡大率（--adaptive-expand）で作ったデータについて、目標の拡大率の区間ごとに AP を出す

  1. 区間分け: <warp-dir>/per_image.csv の scale_expand（目標の拡大率）で画像を分ける
       - 区間の端は DEFAULT_EDGES（0.2 刻み）。変えるときは --edges で端を並べる
           例: 端の区間の枚数が少ないので合わせる  --edges 1.2 1.6 1.8 2.0 2.2 2.4 2.8
       - 区間は [下端, 上端)。最後の区間だけ上端も含む。どの区間にも入らない画像は枚数だけ表示する
  2. 区間ごとの AP（COCOeval の対象画像を区間の画像に絞って評価する。サイズ区分はどちらも元画像の面積）
       - 元の座標    : 元の正解（--gt-orig）× tools/test.py の results.bbox.json（--pred-bbox）
       - 変形後の座標: <warp-dir>/annotations.json × 変形後の座標の検出結果（--pred-deformed）
                       eval_deformed_orig_sizes.py の --area-mode orig と同じ評価
                       （--pred-deformed, --pred-orig は同スクリプトを --save-pred-dir 付きで
                         実行したときに保存される pred_deformed.json, pred_orig.json）
                       --pred-deformed を省略すると、元の座標だけを出す
  表の最初の行 "all" は全画像。tools/test.py / eval_deformed_orig_sizes.py の AP と一致するかを確かめること。

置き場所: projects/Edge_poisson_asap/tools/expand_adapt/eval_ap_by_scale.py
  一つ上の tools/ にある eval_deformed_orig_sizes.py, deformed_predict.py, eval_common.py を使う

使い方（workspace/ で実行）:
  mkdir -p $OUT
  PYTHONPATH=projects/Edge_poisson_asap:$PYTHONPATH \
  python projects/Edge_poisson_asap/tools/expand_adapt/eval_ap_by_scale.py \
      --warp-dir data_ann/<適応的のデータ>/val \
      --gt-orig data_ann/VisDrone/my_val.json \
      --pred-bbox work_dirs/eval_<適応的>/results.bbox.json \
      --pred-deformed work_dirs/eval_<適応的>/deformed_eval/pred_deformed.json \
      --pred-orig work_dirs/eval_<適応的>/deformed_eval/pred_orig.json \
      --out-csv $OUT/ap_by_scale.csv \
      2>&1 | tee $OUT/ap_by_scale.log
"""
import argparse
import contextlib
import csv
import io
import math
import os
import sys

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# 一つ上の tools/（eval_deformed_orig_sizes.py などがある所）と、
# その上の projects/Edge_poisson_asap/（edge_poisson_asap パッケージ）を import の探索先に加える
_TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TOOLS_DIR)
sys.path.insert(0, os.path.dirname(_TOOLS_DIR))
from deformed_predict import load_pred_deformed, make_label2cat                 # noqa: E402
from eval_common import load_json                                               # noqa: E402
from eval_deformed_orig_sizes import load_gt_with_orig_area, orig_det_areas     # noqa: E402

# 区間の端（既定）。目標の拡大率の下限 1.2 から 0.2 刻み
DEFAULT_EDGES = [1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8]
# 表に出す AP の名前（COCOeval の stats[0]〜[5] の順）
METRIC_NAMES = ["mAP", "mAP_50", "mAP_75", "mAP_s", "mAP_m", "mAP_l"]
# COCO のサイズ区分の境目（面積。COCOeval の既定と同じ）
SMALL_MAX, MEDIUM_MAX = 32 ** 2, 96 ** 2
# 最大検出数（mmdet の CocoMetric と同じ。AP は最後の 1000 個まで使った値）
MAX_DETS = [100, 300, 1000]


# ===========================================================================
# 1. 区間分け
# ===========================================================================
def make_bins(per_image_csv, edges):
    """
    per_image.csv の scale_expand で画像を区間に分ける。
    Returns:
      bins   : [(区間の名前, [image_id, ...]), ...]（先頭は全画像の "all"）
      outside: どの区間にも入らなかった画像の数
    """
    if len(edges) < 2 or any(a >= b for a, b in zip(edges[:-1], edges[1:])):
        raise ValueError(f"区間の端は2つ以上で、小さい順に並べてください: {edges}")
    with open(per_image_csv, newline="", encoding="utf-8") as f:
        scales = {int(r["image_id"]): float(r["scale_expand"]) for r in csv.DictReader(f)}

    bins = [("all", sorted(scales))]
    used = 0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        last = i == len(edges) - 2
        # [lo, hi)。最後の区間だけ hi も含む
        ids = sorted(k for k, s in scales.items() if lo <= s < hi or (last and s == hi))
        bins.append((f"[{lo:.2f}, {hi:.2f}" + ("]" if last else ")"), ids))
        used += len(ids)
    return bins, len(scales) - used


# ===========================================================================
# 2. 区間ごとの評価
# ===========================================================================
def count_gt_sizes(coco_gt, img_ids):
    """指定した画像の正解の数（small, medium, large）。COCOeval と同じく crowd と ignore は除く"""
    n = [0, 0, 0]
    for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=img_ids)):
        if a.get("iscrowd", 0) or a.get("ignore", 0):
            continue
        n[0 if a["area"] < SMALL_MAX else 1 if a["area"] < MEDIUM_MAX else 2] += 1
    return n


def eval_subset(coco_gt, coco_dt, img_ids):
    """指定した画像だけで COCO 評価する。計算できない値（その区分に正解がない）は nan"""
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.params.imgIds = img_ids
    ev.params.maxDets = MAX_DETS
    with contextlib.redirect_stdout(io.StringIO()):   # 途中経過と COCO の表を表示しない
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return [float(v) if v > -1 else math.nan for v in ev.stats[:6]]


def evaluate_bins(coco_gt, coco_dt, bins):
    """
    区間ごとに評価する（COCO は全画像分を一度だけ作り、評価する画像だけを区間ごとに絞る）。
    Returns: [{"bin", "n_img", "n_gt_s", "n_gt_m", "n_gt_l", "mAP", ...}, ...]
    """
    known = set(coco_gt.getImgIds())
    missing = [i for i in bins[0][1] if i not in known]
    if missing:
        print(f"  注意: per_image.csv の {len(missing)} 枚が正解にありません（例: {missing[:5]}）")
    rows = []
    for label, ids in bins:
        ids = [i for i in ids if i in known]
        n_s, n_m, n_l = count_gt_sizes(coco_gt, ids)
        ap = eval_subset(coco_gt, coco_dt, ids) if ids else [math.nan] * 6
        rows.append({"bin": label, "n_img": len(ids), "n_gt_s": n_s, "n_gt_m": n_m, "n_gt_l": n_l,
                     **dict(zip(METRIC_NAMES, ap))})
    return rows


def load_orig(gt_orig, pred_bbox):
    """元の座標: 元の正解と results.bbox.json"""
    with contextlib.redirect_stdout(io.StringIO()):   # COCO の読み込み表示を出さない
        coco_gt = COCO(gt_orig)
        coco_dt = coco_gt.loadRes(pred_bbox)
    return coco_gt, coco_dt


def load_deformed(warp_dir, gt_orig, pred_deformed_path, pred_orig_path):
    """
    変形後の座標: eval_deformed_orig_sizes.py（--area-mode orig）と同じ読み方。
    正解・検出とも、面積だけ元画像のものにする（サイズ区分を元の座標の評価とそろえる）
    """
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = load_gt_with_orig_area(os.path.join(warp_dir, "annotations.json"), gt_orig)
    # json の検出結果を読む前提なので、クラスの対応（pkl 用の classes）は指定しない
    label2cat = make_label2cat(coco_gt.dataset["categories"], None)
    preds_deformed = load_pred_deformed(pred_deformed_path, label2cat)
    det_areas = orig_det_areas(preds_deformed, load_json(pred_orig_path))   # 順番の対応も確かめる
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(preds_deformed)
    # loadRes は渡した順に id を 1, 2, ... と付けるので、その順に面積を元画像のものへ置き換える
    for ann_id, area in zip(sorted(coco_dt.anns), det_areas):
        coco_dt.anns[ann_id]["area"] = area
    return coco_gt, coco_dt


# ===========================================================================
# 3. 表示と保存
# ===========================================================================
def print_table(title, rows):
    """区間ごとの表を表示する（nan は '-'）"""
    print(f"\n=== {title} ===")
    print(f"{'bin':<14}{'n_img':>6}{'gt_s':>7}{'gt_m':>7}{'gt_l':>6}" + "".join(f"{m:>8}" for m in METRIC_NAMES))
    for r in rows:
        print(f"{r['bin']:<14}{r['n_img']:>6}{r['n_gt_s']:>7}{r['n_gt_m']:>7}{r['n_gt_l']:>6}"
              + "".join(f"{r[m]:>8.3f}" if not math.isnan(r[m]) else f"{'-':>8}" for m in METRIC_NAMES))


def save_csv(path, results):
    """結果を CSV に保存する（1行 = 座標系 × 区間）。results: {座標系の名前: 区間ごとの結果}"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = ["coords", "bin", "n_img", "n_gt_s", "n_gt_m", "n_gt_l"] + METRIC_NAMES
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for coords, rows in results.items():
            for r in rows:
                writer.writerow({"coords": coords, **r})


def parse_args():
    p = argparse.ArgumentParser(description="目標の拡大率の区間ごとに AP を出す（元の座標・変形後の座標）")
    p.add_argument("--warp-dir", required=True,
                   help="適応的のデータ（make_deformed_dataset.py の --out-dir。per_image.csv, annotations.json がある所）")
    p.add_argument("--gt-orig", required=True, help="元の正解 json（例: my_val.json）")
    p.add_argument("--pred-bbox", required=True, help="tools/test.py の results.bbox.json（元の座標）")
    p.add_argument("--pred-deformed", default=None,
                   help="変形後の座標の検出結果 pred_deformed.json（省略すると元の座標だけ評価する）")
    p.add_argument("--pred-orig", default=None, help="同じ検出を元の座標へ戻した pred_orig.json")
    p.add_argument("--edges", type=float, nargs="+", default=DEFAULT_EDGES,
                   help=f"区間の端（小さい順）。既定 {DEFAULT_EDGES}")
    p.add_argument("--out-csv", default=None, help="結果を保存する CSV（任意）")
    args = p.parse_args()
    if (args.pred_deformed is None) != (args.pred_orig is None):
        p.error("変形後の座標を評価するときは --pred-deformed と --pred-orig の両方が必要です")
    return args


def main():
    args = parse_args()
    per_image = os.path.join(args.warp_dir, "per_image.csv")
    bins, n_outside = make_bins(per_image, args.edges)
    print(f"区間分け: {per_image} の scale_expand, 端 {args.edges}")
    print("  区間ごとの枚数: " + ", ".join(f"{label} {len(ids)}" for label, ids in bins[1:])
          + (f"（範囲外 {n_outside} 枚）" if n_outside else ""))

    results = {}   # 座標系の名前 -> 区間ごとの結果
    results["orig"] = evaluate_bins(*load_orig(args.gt_orig, args.pred_bbox), bins)
    print_table("元の座標（元画像のサイズ区分）", results["orig"])
    if args.pred_deformed:
        results["deformed"] = evaluate_bins(
            *load_deformed(args.warp_dir, args.gt_orig, args.pred_deformed, args.pred_orig), bins)
        print_table("変形後の座標（元画像のサイズ区分）", results["deformed"])
    if args.out_csv:
        save_csv(args.out_csv, results)
        print(f"\n保存: {args.out_csv}")


if __name__ == "__main__":
    main()