"""
tools/eval_warped_coords.py

オラクル実験の評価（変形後の画像の座標。サイズ区分だけ元の画像のものを使う）。
検出結果を元の座標へ戻さず、変形後の正解（val の annotations.json）と比べる。
戻す処理の誤差が入らないので、「物体を大きく写すと検出器がよく見つけられるか」だけを測れる。

サイズ区分（small / medium / large）の決め方:
  - 正解: annotations.json の area（元の画像での面積のまま保存してある）で決まる
  - 誤検出（どの正解とも一致しなかった検出）: COCO の評価では検出の面積で区分が決まる。
    変形後の面積のままだと、拡大した物体のまわりの誤検出が大きい区分に流れるので、
    次のどちらかを選ぶ（--dt-area。既定は両方で評価する）
      orig : 検出枠の中心が入った物体の倍率 s で、面積を s^2 で割って元の大きさに直す
             （どの物体の枠にも入らない検出は倍率 1 とみなす。背景がどれだけ縮んだかは使わない）
      raw  : 変形後の面積のまま（mmdet の test.py の評価と同じ考え方。比較用）
  - 正解と一致した検出は、一致した正解の区分に入る（どちらでも同じ）

入力（倍率ごと）:
  {work-root}/a{倍率}/results.bbox.json                 変形後の画像での検出結果
  {data-root}/{prefix}_a{倍率}/val/annotations.json     変形後の座標の正解（area は元の値）
  {data-root}/{prefix}_a{倍率}/val/transforms.json      物体ごとの倍率（orig のとき）
出力:
  {work-root}/a{倍率}/warped_{方式}.log          評価のログ（COCO の 12 項目）
  {work-root}/eval_warped_coords_summary.md      全倍率・全方式の表と、いちばん小さい倍率との差（引き算）
  {work-root}/eval_warped_coords_summary.csv     同じ表（CSV）
  {work-root}/eval_warped_coords.log             このツールのログ
  maxDets は eval_orig_coords.py と同じ pycocotools の既定（1 / 10 / 100）なので、2 つの表は直接比べられる

実行場所: workspace（いちばん上）。PYTHONPATH の設定は不要（oracle パッケージはこのファイルの場所から読み込む）
使い方の例:
  python projects/Oracle_exp/tools/eval_warped_coords.py \
      --work-root work_dirs/oracle_shift --data-root data_ann --prefix VisDrone_oracle_shift \
      --area-ratios 1 1.25 1.5 1.75 2

前回からの変更点: 新規作成
"""
import argparse
import contextlib
import io
import json
import os
import sys

from pycocotools.coco import COCO

# oracle パッケージ（このファイルの 1 つ上のフォルダ）を読み込めるようにする
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from oracle.coco_eval import evaluate_coco, load_records, setup_logger, write_summary   # noqa: E402
from oracle.transform import find_cluster_for_point                                   # noqa: E402


def detection_areas(dets, clusters, mode):
    """
    サイズ区分を決めるための検出の面積（dets と同じ順）。
    mode = "orig": 中心が入った物体の倍率 s で s^2 で割る（入らなければ倍率 1）
    mode = "raw" : 変形後の面積のまま
    """
    areas = []
    for d in dets:
        x, y, w, h = d["bbox"]
        s = 1.0
        if mode == "orig":
            c = find_cluster_for_point(x + w / 2, y + h / 2, clusters.get(d["image_id"], []))
            if c is not None:
                s = float(c["scale"])
        areas.append(w * h / (s * s))
    return areas


def parse_args():
    """コマンドライン引数を読む。パスは workspace からの相対パス。"""
    p = argparse.ArgumentParser(description="オラクル実験の検出結果を変形後の座標で評価する（サイズ区分は元の大きさ）")
    p.add_argument("--work-root", required=True, help="学習・テストの出力の場所（a{倍率}/results.bbox.json がある所）")
    p.add_argument("--data-root", required=True, help="データセットの親フォルダ（例: data_ann）")
    p.add_argument("--prefix", required=True, help="データセットのフォルダ名の先頭（例: VisDrone_oracle_shift）")
    p.add_argument("--area-ratios", type=float, nargs="+", required=True, help="評価する面積比（例: 1 1.25 1.5）")
    p.add_argument("--dt-area", nargs="+", default=["orig", "raw"], choices=["orig", "raw"],
                   help="誤検出のサイズ区分を決める面積（orig: 元の大きさに直す / raw: 変形後のまま）。既定は両方")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.work_root, exist_ok=True)
    logger = setup_logger(os.path.join(args.work_root, "eval_warped_coords.log"))
    logger.info(f"args={vars(args)}")

    rows = []
    for ratio in args.area_ratios:
        tag = f"a{ratio:.2f}"
        work_dir = os.path.join(args.work_root, tag)
        val_dir = os.path.join(args.data_root, f"{args.prefix}_{tag}", "val")
        det_path = os.path.join(work_dir, "results.bbox.json")
        if not os.path.exists(det_path):
            logger.warning(f"{tag}: テスト結果がないので飛ばします（{det_path}）")
            continue
        with open(det_path) as f:
            dets = json.load(f)
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt = COCO(os.path.join(val_dir, "annotations.json"))   # 変形後の座標の正解（倍率ごとに違う）
        _, clusters = load_records(os.path.join(val_dir, "transforms.json"))

        for mode in args.dt_area:
            name = f"dtarea_{mode}"
            stats, text = evaluate_coco(coco_gt, dets, detection_areas(dets, clusters, mode))
            with open(os.path.join(work_dir, f"warped_{name}.log"), "w", encoding="utf-8") as f:
                f.write(f"評価: 変形後の座標 / 倍率={ratio} / 誤検出の面積={mode} / 検出数={len(dets)}\n{text}")
                f.writelines(f"{k}: {v:.4f}\n" for k, v in stats.items())
            logger.info(f"{tag} {name}: mAP={stats['mAP']:.4f} mAP_75={stats['mAP_75']:.4f} "
                        f"mAP_s={stats['mAP_s']:.4f}")
            rows.append({"ratio": ratio, "method": name, **stats})

    write_summary(rows, os.path.join(args.work_root, "eval_warped_coords_summary.md"),
                  os.path.join(args.work_root, "eval_warped_coords_summary.csv"), logger,
                  "オラクル実験の評価（変形後の座標、サイズ区分は元の大きさ）")
    logger.info("完了")


if __name__ == "__main__":
    main()