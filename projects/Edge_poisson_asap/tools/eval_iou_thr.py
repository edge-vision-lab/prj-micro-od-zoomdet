"""
IoU の閾値を自分で決めて AP を測る評価スクリプト
（eval_deformed_orig_sizes.py の IoU 閾値を変えられる版。既定は 0.0025 と 0.5）
測る座標空間は --coord-space で選ぶ:
  deformed : 非一様縮小後の座標（検出器の入力座標）で測る。既定
               正解     : <warp-dir>/annotations.json（変形後の正解）
               検出結果 : 変形後の検出結果（pred_deformed）
               サイズ区分は --area-mode（orig=元画像の面積 / deformed=変形後の面積）
  orig     : 元画像の座標で測る（元座標に戻す処理を含めた最終的な性能）
               正解     : 元画像の正解（--gt-orig。省略すると <warp-dir>/settings.json の "ann"）
               検出結果 : 逆写像で元座標に戻した検出結果（pred_orig）
               サイズ区分は元画像の面積（--area-mode deformed は使えない）
  both     : 上の2つを続けて出す（推論は1回だけ）

一様縮小のモデルを測るとき（--gt と --pred を渡す。--warp-dir などは使わない）:
  一様縮小では mmdet が検出を元画像の座標に戻してから保存するので、元座標の正解と検出結果だけで測る
    正解     : --gt（元画像の正解。my_val.json など）
    検出結果 : --pred（tools/test.py の results.bbox.json、または --out の pkl）
  x と y を別々の倍率で縮めても IoU は変わらないので、縮小後の座標で測っても（丸めを除き）同じ値になる

もとにしたもの: eval_deformed_orig_sizes.py
  - 正解・検出結果の用意（推論 / 読み込み）、最大検出数（100, 300, 1000）は同じ
    （正解の読み込み・検出の元面積・検出結果の取得は、そのファイルの関数をそのまま使う）
  - 違うところ
      * COCOeval の IoU の閾値を --iou-thrs で指定した値にする（既定: 0.0025 0.5）
      * COCOeval.summarize() は IoU の閾値が 0.50:0.95 の 10 個である前提で作られているので使わず、
        precision の配列から自分で AP を計算して表にする
      * 「0.50:0.95 の平均（mAP）」は出さない
      * AP は閾値ごとに、最大検出数 1000 個で計算する（COCO の summarize で mAP_50 などを出すときと同じ）
  - 確認の目安: --iou-thrs に 0.5 を入れると
      deformed : eval_deformed_orig_sizes.py の mAP_50 と一致するはず
      orig     : tools/test.py（OriginalCoordsCocoMetric）の bbox_mAP_50 と一致するはず
      一様縮小 : tools/test.py（CocoMetric）の bbox_mAP_50 と一致するはず
  - 元座標で測るときは、変形後の正解（annotations.json）にある画像だけを評価に使う

置き場所: projects/Edge_poisson_asap/tools/eval_iou_thr.py
          （eval_deformed_orig_sizes.py, deformed_predict.py, eval_common.py と同じフォルダ）

使い方（workspace/ で実行）:
  # 保存済みの検出結果を読み込んで、変形後の座標と元座標の両方で IoU 0.0025 と 0.5 の AP を出す
  # （元画像の正解は settings.json から決まるので --gt-orig は省略。別のものを使うときだけ指定する）
  mkdir -p $OUT/eval_iou
  PYTHONPATH=projects/Edge_poisson_asap:$PYTHONPATH python projects/Edge_poisson_asap/tools/eval_iou_thr.py \
      --warp-dir data_ann/VisDrone_poisson_asap_mean3_3-05/val \
      --pred-deformed $OUT/deformed_eval/pred_deformed.json \
      --pred-orig $OUT/deformed_eval/pred_orig.json \
      --coord-space both --iou-thrs 0.0025 0.5 \
      2>&1 | tee $OUT/eval_iou/eval_iou_thr.log

  # 推論して評価する場合は、eval_deformed_orig_sizes.py と同じく --config / --checkpoint / --score-thr を渡す

  # 一様縮小のモデル: tools/test.py で保存した元座標の検出結果を IoU 0.0025 と 0.5 で測る
  PYTHONPATH=projects/Edge_poisson_asap:$PYTHONPATH python projects/Edge_poisson_asap/tools/eval_iou_thr.py \
      --gt data_ann/VisDrone/my_val.json \
      --pred $OUT/results.bbox.json \
      --iou-thrs 0.0025 0.5 \
      2>&1 | tee $OUT/eval_iou_thr.log
"""
import argparse
import os

import numpy as np
from pycocotools.cocoeval import COCOeval

from eval_common import load_json, replace_area_by_id, resolve_gt_orig, text_width
from eval_deformed_orig_sizes import get_predictions, load_gt_with_orig_area, orig_det_areas

# COCOeval の面積の区分の並び（params.areaRngLbl と同じ順）: all, small, medium, large
AREA_LABELS = [("", 0), ("_s", 1), ("_m", 2), ("_l", 3)]
# AP の計算に使う最大検出数の番号（maxDets = [100, 300, 1000] の最後 = 1000 個）
MAXDET_IDX = -1
# 座標空間の表示名
SPACE_NAMES = {"deformed": "非一様縮小後の座標", "orig": "元画像の座標"}


# ===========================================================================
# AP の計算
# ===========================================================================
def mean_precision(precisions, t_idx, area_idx, k=None):
    """
    precision の配列（[IoU の閾値, 再現率, クラス, 面積の区分, 最大検出数]）から AP を求める。
    t_idx   : IoU の閾値の番号
    area_idx: 面積の区分の番号（0=all, 1=small, 2=medium, 3=large）
    k       : クラスの番号（None なら全クラスをまとめて平均 = mAP）
    計算できない所（-1）は除いて平均する。全部 -1 なら nan。
    """
    if k is None:
        p = precisions[t_idx, :, :, area_idx, MAXDET_IDX]
    else:
        p = precisions[t_idx, :, k, area_idx, MAXDET_IDX]
    p = p[p > -1]                                              # 計算できない所（-1）は除く
    return float(np.mean(p)) if p.size else float("nan")


def thr_name(thr):
    """IoU の閾値を列名用の文字列にする（例: 0.0025 → '0.0025', 0.5 → '0.5'）"""
    return f"{thr:g}"


def evaluate(coco_gt, preds, iou_thrs, det_areas=None, img_ids=None):
    """
    IoU の閾値を iou_thrs にして COCO 評価する（最大検出数は mmdet と同じ 100, 300, 1000）。
    det_areas: 渡したときは、検出の area をこの値（元画像の面積）に置き換えてから評価する
    img_ids  : 渡したときは、この画像だけを評価に使う（None なら正解にある全画像）
    Returns:
      overall  : {IoU の閾値: {"AP": .., "AP_s": .., "AP_m": .., "AP_l": ..}}
      classwise: [(クラス名, {IoU の閾値: {同上}}), ...]
    """
    coco_dt = coco_gt.loadRes(preds)
    if det_areas is not None:
        # loadRes は渡した順に id を 1, 2, ... と付け、area を箱の大きさで計算する。
        # その area を元画像の面積に置き換える（eval_deformed_orig_sizes.py と同じ）
        for ann_id, area in zip(sorted(coco_dt.anns), det_areas):
            coco_dt.anns[ann_id]["area"] = area

    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.params.maxDets = [100, 300, 1000]
    ev.params.iouThrs = np.array(iou_thrs, dtype=np.float64)  # IoU の閾値を差し替える
    if img_ids is not None:
        ev.params.imgIds = sorted(img_ids)
    ev.evaluate()
    ev.accumulate()
    # summarize() は閾値 0.50:0.95 前提なので呼ばない

    precisions = ev.eval["precision"]
    overall = {}
    for t, thr in enumerate(iou_thrs):
        overall[thr] = {f"AP{suf}": mean_precision(precisions, t, a) for suf, a in AREA_LABELS}

    classwise = []
    for k, cat_id in enumerate(ev.params.catIds):
        # loadCats は id が numpy の整数だと None を返すことがあるので、辞書から直接引く
        name = coco_gt.cats[int(cat_id)]["name"]
        per_thr = {thr: {f"AP{suf}": mean_precision(precisions, t, a, k) for suf, a in AREA_LABELS}
                   for t, thr in enumerate(iou_thrs)}
        classwise.append((name, per_thr))
    return overall, classwise


# ===========================================================================
# 表示
# ===========================================================================
def print_overall(overall, title):
    """全体の AP を「IoU の閾値 × 面積の区分」の表で表示する"""
    cols = [f"AP{suf}" for suf, _ in AREA_LABELS]
    print(f"\n全体の AP（{title}・最大検出数 1000）:")
    print(f"{'IoU':>8}" + "".join(f"{c:>9}" for c in cols))
    for thr, values in overall.items():
        print(f"{thr_name(thr):>8}" + "".join(f"{values[c]:>9.3f}" for c in cols))


def print_classwise(classwise, iou_thrs, title):
    """
    クラス別の AP を表示する。
    列: 各 IoU の閾値の AP（全サイズ）と、各閾値の AP_s / AP_m / AP_l
    （クラス名が日本語でも列がそろうよう、表示幅で空白を足す）
    """
    cols = [(thr, f"AP{suf}") for thr in iou_thrs for suf, _ in AREA_LABELS]
    headers = [f"{c}@{thr_name(thr)}" for thr, c in cols]
    col_w = max(9, max(len(h) for h in headers) + 1)          # 列の幅（見出しが入る長さ）
    name_w = max([text_width("class")] + [text_width(n) for n, _ in classwise])
    print(f"\nクラス別の AP（{title}）:")
    print("class" + " " * (name_w - text_width("class")) + "".join(f"{h:>{col_w}}" for h in headers))
    for name, per_thr in classwise:
        print(name + " " * (name_w - text_width(name))
              + "".join(f"{per_thr[thr][c]:>{col_w}.3f}" for thr, c in cols))


# ===========================================================================
# 引数
# ===========================================================================
def parse_args():
    """eval_deformed_orig_sizes.py と同じ引数に --iou-thrs と --coord-space を足したもの"""
    p = argparse.ArgumentParser(description="IoU の閾値を指定して AP を測る（変形後の座標 / 元座標 / 一様縮小）")
    # 一様縮小のモデルを測るとき（この2つを渡すと、下の非一様縮小用の引数は使わない）
    p.add_argument("--gt", default=None, help="一様縮小: 元画像の座標の正解（my_val.json など）")
    p.add_argument("--pred", default=None,
                   help="一様縮小: 元画像の座標の検出結果（tools/test.py の results.bbox.json、または --out の pkl）")
    # 非一様縮小のモデルを測るとき
    p.add_argument("--warp-dir", default=None,
                   help="make_deformed_dataset.py の --out-dir（images/, annotations.json, meshes/ がある所）")
    p.add_argument("--gt-deformed", default=None,
                   help="非一様縮小後の座標の正解（省略すると <warp-dir>/annotations.json）")
    p.add_argument("--coord-space", choices=["deformed", "orig", "both"], default="deformed",
                   help="AP を測る座標空間。deformed=変形後、orig=元画像、both=両方")
    p.add_argument("--area-mode", choices=["orig", "deformed"], default="orig",
                   help="変形後の座標で測るときのサイズ区分の面積。orig=元画像、"
                        "deformed=変形後のまま（元座標で測るときは常に元画像の面積）")
    p.add_argument("--gt-orig", default=None,
                   help="元画像の座標の正解（元座標で測るとき、または --area-mode orig のときに使う。"
                        "省略すると <warp-dir>/settings.json の \"ann\"）")
    p.add_argument("--iou-thrs", type=float, nargs="+", default=[0.0025, 0.5],
                   help="AP を測る IoU の閾値（複数可。既定: 0.0025 0.5）")
    # 検出結果を推論で作るとき
    p.add_argument("--config", default=None, help="mmdet の設定ファイル（推論するとき）")
    p.add_argument("--checkpoint", default=None, help="学習済みの重み（推論するとき）")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--score-thr", type=float, default=None,
                   help="推論するときの model.test_cfg.score_thr（省略時は設定ファイルの値）")
    p.add_argument("--save-pred-dir", default=None,
                   help="推論した検出結果（pred_deformed.json / pred_orig.json）の保存先")
    # 検出結果を読み込むとき
    p.add_argument("--pred-deformed", default=None, help="変形後の座標の検出結果（.json か .pkl）")
    p.add_argument("--pred-orig", default=None,
                   help="元座標の検出結果（読み込むときに、元座標で測る / --area-mode orig で使う）")
    p.add_argument("--classes", nargs="*", default=None,
                   help="pkl を読むときだけ使う: 設定の metainfo の classes（ラベル番号→category_id の対応用）")
    # 推論した検出を元座標へ戻すときのボックスの作り方。省略すると --warp-dir の settings.json の値
    from edge_poisson_asap.box_method import add_box_args
    add_box_args(p, from_settings=True)
    args = p.parse_args()

    # IoU の閾値は 0 より大きく 1 以下（COCOeval は「IoU >= 閾値」で当たりにする）
    for thr in args.iou_thrs:
        if not 0.0 < thr <= 1.0:
            p.error(f"--iou-thrs は 0 より大きく 1 以下にしてください: {thr}")

    # 一様縮小のモード（--gt と --pred）
    args.uniform = args.gt is not None or args.pred is not None
    if args.uniform:
        if args.gt is None or args.pred is None:
            p.error("一様縮小で測るときは --gt と --pred の両方が必要です")
        others = [name for name, v in [("--warp-dir", args.warp_dir), ("--config", args.config),
                                        ("--checkpoint", args.checkpoint), ("--pred-deformed", args.pred_deformed),
                                        ("--pred-orig", args.pred_orig), ("--gt-orig", args.gt_orig)] if v is not None]
        if others:
            p.error(f"一様縮小（--gt / --pred）のときは {', '.join(others)} は使いません")
        return args, False, False
    if args.warp_dir is None:
        p.error("非一様縮小で測るときは --warp-dir が必要です（一様縮小なら --gt と --pred）")

    use_infer = args.config is not None or args.checkpoint is not None
    if use_infer == (args.pred_deformed is not None):
        p.error("推論（--config と --checkpoint）か読み込み（--pred-deformed）のどちらか一方を指定してください")
    if use_infer and (args.config is None or args.checkpoint is None):
        p.error("推論するときは --config と --checkpoint の両方が必要です")
    if args.coord_space == "orig" and args.area_mode == "deformed":
        p.error("元座標で測るときのサイズ区分は元画像の面積だけです（--area-mode deformed は使えません）")

    # 元座標の正解・検出結果が要るか（元座標で測る、または変形後の座標で元画像の面積を使う）
    measure_deformed = args.coord_space in ("deformed", "both")
    need_orig = args.coord_space in ("orig", "both") or (measure_deformed and args.area_mode == "orig")
    if need_orig:
        if not use_infer and args.pred_orig is None:
            p.error("読み込みで元座標で測る / --area-mode orig にするときは --pred-orig が必要です")
        # 元画像の正解: 指定がなければ settings.json の "ann"（見つからなければここで止める）
        try:
            args.gt_orig = resolve_gt_orig(args.warp_dir, args.gt_orig)
        except ValueError as e:
            p.error(str(e))
    return args, use_infer, need_orig


# ===========================================================================
# 全体の流れ
# ===========================================================================
def run_deformed(args, coco_gt_def_raw, preds_deformed, preds_orig):
    """非一様縮小後の座標で評価して表示する"""
    use_orig_area = args.area_mode == "orig"
    if use_orig_area:
        # 箱は変形後のまま、正解の面積だけ元画像のものにする
        coco_gt = load_gt_with_orig_area(args.gt_deformed_path, args.gt_orig)
        det_areas = orig_det_areas(preds_deformed, preds_orig)
    else:
        coco_gt, det_areas = coco_gt_def_raw, None
    overall, classwise = evaluate(coco_gt, preds_deformed, args.iou_thrs, det_areas)
    title = f"{SPACE_NAMES['deformed']}・{'元画像' if use_orig_area else '変形後'}のサイズ区分"
    print_classwise(classwise, args.iou_thrs, title)
    print_overall(overall, title)


def run_orig(args, coco_gt_def_raw, preds_orig):
    """元画像の座標で評価して表示する（変形後の正解にある画像だけを使う）"""
    coco_gt = load_gt_with_orig_area(args.gt_orig, None)     # 元画像の正解をそのまま読む
    # 別のデータセットの正解でないかを確かめる（変形後の正解と、アノテーション id・画像 id・クラスが対応するか）
    replace_area_by_id(coco_gt_def_raw.dataset["annotations"], args.gt_orig)
    img_ids = set(coco_gt_def_raw.getImgIds())
    missing = img_ids - set(coco_gt.getImgIds())
    if missing:
        raise ValueError(f"変形後の正解にある画像 id が元画像の正解にありません（{len(missing)} 枚）。"
                         "画像 id が両方でそろっているか確認してください")
    print(f"\n元座標での評価に使う画像: {len(img_ids)} 枚（元画像の正解には {len(coco_gt.getImgIds())} 枚）")
    overall, classwise = evaluate(coco_gt, preds_orig, args.iou_thrs, img_ids=img_ids)
    title = f"{SPACE_NAMES['orig']}・元画像のサイズ区分"
    print_classwise(classwise, args.iou_thrs, title)
    print_overall(overall, title)


def load_uniform_preds(pred_path, coco_gt, classes=None):
    """
    一様縮小の検出結果（元画像の座標）を COCO の検出結果の形（dict のリスト）で読む。
    .json : tools/test.py の results.bbox.json（そのまま使う）
    .pkl  : tools/test.py --out の pkl（deformed_predict.load_pred_deformed で読む。中身の座標はそのまま使う）
    """
    if pred_path.endswith(".pkl"):
        from deformed_predict import load_pred_deformed, make_label2cat
        label2cat = make_label2cat(coco_gt.dataset["categories"], classes)
        preds = load_pred_deformed(pred_path, label2cat)
    else:
        preds = load_json(pred_path)
    # 検出の画像 id がすべて正解にあるか確認する（ないと loadRes で止まるので、先に分かりやすく出す）
    missing = {d["image_id"] for d in preds} - set(coco_gt.getImgIds())
    if missing:
        raise ValueError(f"検出結果の画像 id が正解にありません（{len(missing)} 枚）。正解と検出結果の組み合わせを確認してください")
    return preds


def run_uniform(args):
    """一様縮小のモデルを元画像の座標で評価して表示する"""
    coco_gt = load_gt_with_orig_area(args.gt, None)          # 元画像の正解をそのまま読む
    preds = load_uniform_preds(args.pred, coco_gt, args.classes)
    print(f"検出数: {len(preds)} / 画像: {len(coco_gt.getImgIds())} 枚")
    overall, classwise = evaluate(coco_gt, preds, args.iou_thrs)
    title = "元画像の座標（一様縮小）・元画像のサイズ区分"
    print_classwise(classwise, args.iou_thrs, title)
    print_overall(overall, title)


def main():
    args, use_infer, need_orig = parse_args()
    if args.uniform:
        print(f"IoU の閾値: {', '.join(thr_name(t) for t in args.iou_thrs)} / 一様縮小（元画像の座標）")
        run_uniform(args)
        return
    args.gt_deformed_path = args.gt_deformed or os.path.join(args.warp_dir, "annotations.json")
    print(f"IoU の閾値: {', '.join(thr_name(t) for t in args.iou_thrs)} / 座標空間: {args.coord_space}")

    # 変形後の正解（area もそのまま）。推論するときの画像の一覧にも使う
    coco_gt_def_raw = load_gt_with_orig_area(args.gt_deformed_path, None)

    # 検出結果を用意する。元座標の検出が要るときは get_predictions に area_mode="orig" として渡し、
    # 推論なら逆写像で元座標にも戻してもらう / 読み込みなら --pred-orig を読んでもらう
    pred_args = argparse.Namespace(**vars(args))
    pred_args.area_mode = "orig" if need_orig else "deformed"
    preds_deformed, preds_orig = get_predictions(pred_args, use_infer, coco_gt_def_raw)

    if args.coord_space in ("deformed", "both"):
        run_deformed(args, coco_gt_def_raw, preds_deformed, preds_orig)
    if args.coord_space in ("orig", "both"):
        run_orig(args, coco_gt_def_raw, preds_orig)


if __name__ == "__main__":
    main()