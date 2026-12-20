#!/usr/bin/env python3
"""
学習済みCGP遺伝子(JSON)を読み込み，
  1. 獲得されたフィルタパイプラインの表示
  2. 1個以上のデータセットに対する評価スコア算出（全体 + データセット別）と誤差解析パネルの保存
  3. 任意の単体画像への推論と可視化
を行うスクリプト．

【変更（パッケージ化）】
  projects/Edge_poisson_asap/cgp/infer.py に置き，cgp, evaluator, filters, prepare_data を
  相対 import に変更した．projects/Edge_poisson_asap/ で `python -m cgp.infer ...` として実行する．
  可視化・評価の処理（make_analysis_panel, run_single_image など）は変更なし．

【変更（既定のパス）】
  - --genome を必須にした（以前の既定 results/exp_001/... は今の構成に無いため）
  - --processed-root の既定を <workspace>/data_ann/CGP にした（prepare_data.py の出力先）
  - --out-dir を指定しなければ，遺伝子JSONと同じフォルダの vis_<遺伝子JSON名>_<対象> に保存する
    （対象: --datasets なら分割名，--split-dir なら custom，--image なら single）．
    best_val_genome と last_genome の可視化が同じ場所で上書きされないよう遺伝子名を入れる．
  - --datasets も --split-dir も --image も無いときはエラーにする（以前は data/processed/val を読んでいた）

【変更（ログ）】
  画面に出す内容を {out-dir}/infer.log にも書く（追記．train.py の redirect_to_log を使う）．

使い方の例（projects/Edge_poisson_asap/ で実行）:
  python -m cgp.infer --genome ../../work_dirs/CGP/<出力先>/best_val_genome.json --datasets SeaDronesSee
  python -m cgp.infer --genome ../../work_dirs/CGP/<出力先>/best_val_genome.json --image 画像
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

import cv2
import numpy as np

# 変更: 同じパッケージ内のファイルを相対 import する
from .cgp import PyramidCGPGenome
from .evaluator import (
    DatasetEvaluator,
    SampleData,
    load_datasets,
    resolve_split_dirs,
)
from .filters import build_pyramid_inputs
from .prepare_data import DEFAULT_OUTPUT_DIR, resize_image   # 変更: 前処理済みデータの既定の場所も読む
from .train import redirect_to_log                           # 変更: ログ（train.py と同じ仕組み）

LOG_NAME = "infer.log"   # 変更: ログのファイル名（out-dir の直下に置く）


def default_out_dir(args: argparse.Namespace) -> Path:
    """
    （変更: 追加）--out-dir 未指定時の保存先．遺伝子JSONと同じフォルダの
    vis_<遺伝子JSON名>_<対象> にする（対象: 分割名 / custom / single）．
    """
    if args.image is not None:
        target = "single"
    elif args.datasets:
        target = args.split
    else:
        target = "custom"
    return args.genome.parent / f"vis_{args.genome.stem}_{target}"


def make_analysis_panel(
    sample: SampleData,
    pred: np.ndarray,
    evaluator: DatasetEvaluator,
) -> np.ndarray:
    """
    3連パネル画像を生成する:
      [左: 入力画像 + 検出(緑)/見逃し(赤)枠] | [中: 出力2値画像] | [右: TP/FPオーバーレイ]
    """
    assert sample.bgr_img is not None
    bgr = sample.bgr_img
    h, w = bgr.shape[:2]

    # 各BBoxの占有率を計算して検出/見逃しを判定
    _, pred_01 = cv2.threshold(pred, 0, 1, cv2.THRESH_BINARY)
    ii = cv2.integral(pred_01, sdepth=cv2.CV_32S)

    if sample.areas.size > 0:
        white_counts = (
            ii[sample.y2, sample.x2]
            - ii[sample.y1, sample.x2]
            - ii[sample.y2, sample.x1]
            + ii[sample.y1, sample.x1]
        )
        raw_fills = white_counts.astype(np.float32) / sample.areas
    else:
        raw_fills = np.array([], dtype=np.float32)

    s_box, s_raw, det, n_obj, fp, bg = evaluator.evaluate_single_pred(pred, sample)
    mean_box = s_box / n_obj if n_obj > 0 else 0.0
    mean_raw = s_raw / n_obj if n_obj > 0 else 0.0
    rec = det / n_obj if n_obj > 0 else 0.0
    fpr = fp / bg if bg > 0 else 0.0
    fit = mean_box - evaluator.alpha * fpr

    # 1. 左パネル: 入力画像 + BBox (検出成功=緑, 見逃し=赤)
    left = bgr.copy()
    obj_mask = np.zeros((h, w), dtype=np.uint8)
    for i in range(n_obj):
        x1, y1 = int(sample.x1[i]), int(sample.y1[i])
        x2, y2 = int(sample.x2[i]), int(sample.y2[i])
        obj_mask[y1:y2, x1:x2] = 255
        color = (0, 255, 0) if raw_fills[i] >= evaluator.recall_th else (0, 0, 255)
        cv2.rectangle(left, (x1, y1), (x2, y2), color, 1)

    # 2. 中央パネル: 出力2値画像
    mid = cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR)

    # 3. 右パネル: 誤差解析オーバーレイ
    #    シアン=物体内白(TP), マゼンタ=背景誤検出(FP), 黄=無視領域白
    overlay = bgr.copy()
    pred_white = pred > 0
    tp_area = pred_white & (obj_mask > 0)
    fp_area = pred_white & (sample.bg_mask > 0)
    ign_area = pred_white & (~tp_area) & (~fp_area)

    overlay[tp_area] = (255, 255, 0)   # Cyan (BGR)
    overlay[fp_area] = (255, 0, 255)   # Magenta (BGR)
    overlay[ign_area] = (0, 255, 255)  # Yellow (BGR)
    right = cv2.addWeighted(overlay, 0.55, bgr, 0.45, 0)

    for i in range(n_obj):
        x1, y1 = int(sample.x1[i]), int(sample.y1[i])
        x2, y2 = int(sample.x2[i]), int(sample.y2[i])
        color = (0, 255, 0) if raw_fills[i] >= evaluator.recall_th else (0, 0, 255)
        cv2.rectangle(right, (x1, y1), (x2, y2), color, 1)

    # 3枚を横連結 + 上部にスコアヘッダ帯を追加
    sep = np.full((h, 4, 3), 80, dtype=np.uint8)
    body = np.hstack([left, sep, mid, sep, right])

    header_h = 34
    header = np.full((header_h, body.shape[1], 3), 30, dtype=np.uint8)
    label_prefix = (
        f"[{sample.dataset}] "
        if sample.dataset != "default" and not sample.name.startswith(f"{sample.dataset}_")
        else ""
    )
    info_text = (
        f"{label_prefix}{sample.name} | fit={fit:+.3f} | fill={mean_raw:.3f} | "
        f"fpr={fpr:.3f} | recall={det}/{n_obj} ({rec:.2f}) | "
        f"Box: Green=Det Red=Miss | Overlay: Cyan=TP Magenta=FP Yellow=Ign"
    )
    cv2.putText(
        header,
        info_text,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([header, body])


def _select_vis_indices(
    dataset_sample_indices: Dict[str, List[int]], max_vis: int
) -> Set[int]:
    """複数データセット時に各データセットから均等に可視化対象インデックスを選ぶ．"""
    if max_vis <= 0:
        return set()
    ds_lists = list(dataset_sample_indices.values())
    selected: Set[int] = set()
    pos = 0
    while len(selected) < max_vis:
        added = False
        for lst in ds_lists:
            if pos < len(lst):
                selected.add(lst[pos])
                added = True
                if len(selected) >= max_vis:
                    break
        if not added:
            break
        pos += 1
    return selected


def run_single_image(
    genome: PyramidCGPGenome,
    img_path: Path,
    out_dir: Path,
    max_side: int = 800,
    size_divisor: int = 8,
) -> None:
    """アノテーションなしの任意画像1枚へリサイズ・適用して保存する．"""
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"画像を読み込めませんでした: {img_path}")

    # ピラミッド縮小時の端数ズレを防ぐため 2^(num_levels-1) 以上の倍数へ揃える
    min_div = 1 << (genome.num_levels - 1)
    divisor = max(size_divisor, min_div)
    if divisor % min_div != 0:
        divisor = ((divisor + min_div - 1) // min_div) * min_div

    orig_h, orig_w = bgr.shape[:2]
    bgr, _, _ = resize_image(bgr, max_side=max_side, size_divisor=divisor)
    nh, nw = bgr.shape[:2]
    print(f"[INFO] 単体画像リサイズ: {orig_w}x{orig_h} -> {nw}x{nh} (max_side={max_side}, divisor={divisor})")

    pyr = build_pyramid_inputs(bgr, num_levels=genome.num_levels)
    pred = genome.forward(pyr)

    overlay = bgr.copy()
    overlay[pred > 0] = (0, 255, 0)
    blended = cv2.addWeighted(overlay, 0.45, bgr, 0.55, 0)

    mid = cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR)
    sep = np.full((nh, 4, 3), 80, dtype=np.uint8)
    panel = np.hstack([bgr, sep, mid, sep, blended])

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{img_path.stem}_pred.png"
    cv2.imwrite(str(out_path), panel)
    print(f"[INFO] 推論結果を保存しました: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="学習済みCGP遺伝子による推論と可視化 (複数データセット対応)"
    )
    parser.add_argument(
        "--genome",
        type=Path,
        required=True,   # 変更: 以前の既定 results/exp_001/... は今の構成に無いので必須にした
        help="train.py が出力した遺伝子JSONパス (例: ../../work_dirs/CGP/<出力先>/best_val_genome.json)",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=None,
        help="評価するデータセット名を1個以上指定 (例: --datasets VisDrone2019 SeaDronesSee HERIDAL)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=("train", "val", "test"),
        help="--datasets 指定時の評価分割 (デフォルト: val)",
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,   # 変更: 既定を <workspace>/data_ann/CGP に
        help="--datasets 指定時の前処理済みデータルート (<root>/<dataset>/<split>)",
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        nargs="+",
        default=None,
        help="--datasets 未指定時に使用する評価対象ディレクトリ (複数指定可)",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="任意の単体画像へ推論する場合に指定 (指定時は --datasets / --split-dir より優先)",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=None,
        help="--image 指定時の長辺リサイズ目標(px)．未指定時はJSON設定または800を使用 (0でリサイズなし)",
    )
    parser.add_argument(
        "--size-divisor",
        type=int,
        default=None,
        help="--image 指定時の縦横サイズ倍数．未指定時はJSON設定または8を使用",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,   # 変更: 未指定なら遺伝子JSONと同じフォルダの vis_<遺伝子JSON名>_<対象>
        help="可視化画像の出力先ディレクトリ (未指定なら <遺伝子JSONのフォルダ>/vis_<遺伝子JSON名>_<対象>)",
    )
    parser.add_argument("--max-vis", type=int, default=30, help="可視化保存する最大枚数")

    # 評価設定の上書き (未指定時はJSON内の eval_config を継承)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--cap-ratio", type=float, default=None)
    parser.add_argument("--cap-weight", type=float, default=None)
    parser.add_argument("--recall-th", type=float, default=None)
    parser.add_argument(
        "--balance-datasets",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="複数データセット時のデータセット等重み平均を有効/無効化 (未指定時はJSON設定を継承)",
    )
    args = parser.parse_args()

    # 変更: 読み込む対象が何も無ければ止める（以前は data/processed/val を読んでいた）
    if args.image is None and not args.datasets and not args.split_dir:
        parser.error("--datasets, --split-dir, --image のいずれかを指定してください")

    # 変更: 出力先を決めてすぐログを始める（以降の表示・エラーが infer.log に残る）
    if args.out_dir is None:
        args.out_dir = default_out_dir(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    redirect_to_log(args.out_dir / LOG_NAME)
    print("=" * 70)
    print(f"開始: {time.strftime('%Y-%m-%d %H:%M:%S')}（コンテナの時刻．UTC）")
    print(f"コマンド: python -m cgp.infer {' '.join(sys.argv[1:])}")
    print(f"[INFO] 出力先: {args.out_dir}")

    if not args.genome.exists():
        raise FileNotFoundError(f"遺伝子ファイルが見つかりません: {args.genome}")

    with args.genome.open("r", encoding="utf-8") as f:
        data = json.load(f)

    genome = PyramidCGPGenome.from_dict(data["genome"])
    saved_cfg = data.get("eval_config") or {}

    print(f"[INFO] 読み込み完了: {args.genome} (gen={data.get('generation', '?')})")
    print(genome.describe())

    if args.image is not None:
        max_side = (
            args.max_side
            if args.max_side is not None
            else int(saved_cfg.get("max_side", 800))
        )
        size_divisor = (
            args.size_divisor
            if args.size_divisor is not None
            else int(saved_cfg.get("size_divisor", 8))
        )
        run_single_image(
            genome,
            args.image,
            args.out_dir,
            max_side=max_side,
            size_divisor=size_divisor,
        )
        return

    alpha = args.alpha if args.alpha is not None else float(saved_cfg.get("alpha", 1.2))
    cap_ratio = (
        args.cap_ratio
        if args.cap_ratio is not None
        else float(saved_cfg.get("cap_ratio", 0.5))
    )
    cap_weight = (
        args.cap_weight
        if args.cap_weight is not None
        else float(saved_cfg.get("cap_weight", 0.0))
    )
    recall_th = (
        args.recall_th
        if args.recall_th is not None
        else float(saved_cfg.get("recall_th", 0.2))
    )
    balance_datasets = (
        args.balance_datasets
        if args.balance_datasets is not None
        else bool(saved_cfg.get("balance_datasets", True))
    )

    split_specs = resolve_split_dirs(
        processed_root=args.processed_root,
        datasets=args.datasets,
        split=args.split,
        explicit_dirs=args.split_dir,
        default_dir=None,   # 変更: 既定のディレクトリは使わない（未指定は上でエラーにしている）
    )
    samples = load_datasets(
        split_specs, num_levels=genome.num_levels, keep_bgr=True
    )
    evaluator = DatasetEvaluator(
        samples,
        alpha=alpha,
        cap_ratio=cap_ratio,
        cap_weight=cap_weight,
        recall_th=recall_th,
        strict_noise_check=False,
        balance_datasets=balance_datasets,
    )

    vis_indices = _select_vis_indices(evaluator.dataset_sample_indices, args.max_vis)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    preds = []
    saved_vis = 0
    for idx, sample in enumerate(samples):
        pred = genome.forward(sample.pyramid)
        preds.append(pred)
        if idx in vis_indices:
            panel = make_analysis_panel(sample, pred, evaluator)
            out_name = (
                sample.name
                if sample.dataset == "default"
                or sample.name.startswith(f"{sample.dataset}_")
                else f"{sample.dataset}_{sample.name}"
            )
            cv2.imwrite(str(args.out_dir / out_name), panel)
            saved_vis += 1

    res, per_ds = evaluator.evaluate_predictions_detailed(preds)
    agg_label = (
        "dataset_balanced"
        if (balance_datasets and len(per_ds) > 1)
        else "micro"
    )

    print("\n=== 全体評価結果 ===")
    print(f"  Datasets     : {list(per_ds.keys())} (agg={agg_label})")
    print(f"  Samples      : {len(samples)} (Total objects: {res.num_objects})")
    print(f"  Mode         : {evaluator.mode_name} (alpha={alpha}, cap_w={cap_weight}, cap_r={cap_ratio})")
    print(f"  Fitness      : {res.fitness:+.4f}")
    print(f"  Box Score    : {res.mean_box_score:.4f}")
    print(f"  Raw Fill     : {res.mean_raw_fill:.4f}")
    print(f"  FPR          : {res.fpr:.4f}")
    print(f"  Obj Recall   : {res.obj_recall:.4f} (th={recall_th})")
    print(f"  Vis Saved To : {args.out_dir} ({saved_vis} 枚)")

    if len(per_ds) > 1:
        print("\n=== データセット別評価結果 ===")
        for ds_name, r in per_ds.items():
            n_samp = len(evaluator.dataset_sample_indices.get(ds_name, []))
            print(
                f"  {ds_name:14s} (samples={n_samp:3d}, objs={r.num_objects:5d}): "
                f"fit={r.fitness:+.4f} | box={r.mean_box_score:.4f} | "
                f"fill={r.mean_raw_fill:.4f} | fpr={r.fpr:.4f} | rec={r.obj_recall:.4f}"
            )


if __name__ == "__main__":
    main()