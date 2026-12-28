#!/usr/bin/env python3
r"""
measure_map_coverage.py
拡大／縮小マップが，正解（GT）の枠をどれくらい白（拡大領域）で覆っているかを測る．
エッジ版・CGP版のどちらのマップにも使える（1回の実行で1種類．比べるときは2回実行する）．

測るもの:
  被覆率 r : 物体1個ごとの，枠の中の白の割合（0 = まったく白くない，1 = 全部白）
  p        : 画像1枚ごとの，マップ全体の白の割合

出力（--out-dir の下）:
  coverage.log      : 設定と集計の表（追記）
  coverage_hist.png : 被覆率のヒストグラム（サイズ区分ごとに色分けした積み上げ）

ログの表の見方（行は 全体 / サイズ別 / クラス別 / クラス×サイズ別）:
  n             : 物体の数
  mean, median  : 被覆率の平均と中央値
  r=0           : まったく白くない物体の割合（完全な見落とし）
  r>=0.5 など   : 被覆率がその値以上の物体の割合（マップの再現率．基準をどこに置くかで値が変わる）
  r=1           : 枠が全部白い物体の割合
再現率は，マップを全部白にすれば 1 になる．必ず p（マップ全体の白の割合）と一緒に見ること．

既存のコードから使っているもの:
  poisson_asap_image.py    : add_map_args, validate_map_args, describe_map_method, get_region_map
                             （make_deformed_dataset.py と同じ引数・同じ関数でマップを作る）
  compare_detections_lib.py: load_gt, SIZE_NAMES
  compare_detections.py    : Tee, make_groups, print_table
  eval_common.py           : load_json, group_by_image

置き場所: projects/Edge_poisson_asap/tools/measure_map_coverage.py
使い方の例（workspace/ で実行）:
  # CGP
  PYTHONPATH=projects/Edge_poisson_asap:$PYTHONPATH \
  python projects/Edge_poisson_asap/tools/measure_map_coverage.py \
      --ann data_ann/SeaDronesSee/my_val.json \
      --img-dir data/SeaDronesSee/images/val \
      --map-method cgp \
      --cgp-genome work_dirs/CGP/20261218_040059_SeaDronesSee_learned_a1.2_cw0_s42/best_val_genome.json \
      --out-dir work_dirs/map_coverage/sds_val_cgp1

  # エッジ（内容サイズ版）
  PYTHONPATH=projects/Edge_poisson_asap:$PYTHONPATH \
  python projects/Edge_poisson_asap/tools/measure_map_coverage.py \
      --ann data_ann/SeaDronesSee/my_val.json \
      --img-dir data/SeaDronesSee/images/val \
      --map-method edge --map-scale 1.0 \
      --out-dir work_dirs/map_coverage/sds_val_edge_map1

【変更】--exclude-cgp-data を追加した．CGP の学習・選択に使った画像を除いて測る
        （使った画像では値が高く出るため．複数の条件を比べるときは，全条件で同じフォルダを渡して，測る画像をそろえる）．

動作確認（被覆率の計算を小さなマップで確かめる）:
  上のコマンドに --selftest だけを付けて実行する（ほかの引数は不要）
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")   # plt.show() が使えない環境なので，画像の保存だけを行う
import matplotlib.pyplot as plt
import numpy as np

from compare_detections import Tee, make_groups, print_table
from compare_detections_lib import SIZE_NAMES, load_gt
from edge_poisson_asap.poisson_asap_image import (
    add_map_args,
    describe_map_method,
    get_region_map,
    validate_map_args,
)
from eval_common import group_by_image, load_json

RECALL_THRS = (0.5, 0.8, 0.9)   # 「覆えている」とみなす被覆率の基準（表の列になる）
EPS = 1e-6                      # 小数の誤差で r=0, r=1 の判定がずれないようにするための値


# =====================================================================
# 被覆率の計算
# =====================================================================

def box_coverage(region_map, boxes):
    """
    0/1 マップ region_map (H, W) の上で，枠 (N, 4) [x, y, w, h] の中の白の割合 (N,) を返す．

    縮小後の物体は数画素しかなく，枠の座標を整数に丸めると割合が大きく変わる．
    そのため，枠の端が画素の途中にあれば，その画素は重なっている面積の分だけ数える．
    （積分画像＝左上からの白の合計を，小数の位置で線形に補間すると，ちょうどこの面積になる）
    マップの外にはみ出した部分は数えない．
    """
    h, w = region_map.shape
    integral = cv2.integral(region_map.astype(np.uint8), sdepth=cv2.CV_64F)   # (H+1, W+1)

    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    x1, y1 = np.clip(b[:, 0], 0, w), np.clip(b[:, 1], 0, h)
    x2, y2 = np.clip(b[:, 0] + b[:, 2], 0, w), np.clip(b[:, 1] + b[:, 3], 0, h)

    def white_sum(x, y):
        """左上 (0, 0) から (x, y) までの白の面積（x, y は小数でよい）"""
        c = np.minimum(x.astype(int), w - 1)   # 左側の列番号
        r = np.minimum(y.astype(int), h - 1)   # 上側の行番号
        fx, fy = x - c, y - r                  # 画素の中での位置（0〜1）
        return ((1 - fy) * ((1 - fx) * integral[r, c] + fx * integral[r, c + 1])
                + fy * ((1 - fx) * integral[r + 1, c] + fx * integral[r + 1, c + 1]))

    white = white_sum(x2, y2) - white_sum(x1, y2) - white_sum(x2, y1) + white_sum(x1, y1)
    area = (x2 - x1) * (y2 - y1)
    return np.clip(white / np.maximum(area, 1e-9), 0.0, 1.0)


def process_image(job):
    """
    画像1枚のマップを作り，(p, 物体ごとの被覆率のリスト) を返す．画像を読めなければ None．
    job: (画像のパス, 元座標の枠のリスト, マップの設定)
    """
    path, boxes, cfg = job
    img = cv2.imread(path)
    if img is None:
        return None
    # 変更: 画像の名前も渡す（エッジ版の get_expand_region は name が必須のため．
    #       make_deformed_dataset.py と同じ渡し方．show_img=False なので確認用の画像は保存されない）
    region_map = get_region_map(img, cfg["box"], cfg["map_scale"], Path(path).stem, show_img=False,
                                map_method=cfg["map_method"], cgp_genome=cfg["cgp_genome"])
    region_map = (region_map > 0).astype(np.uint8)
    p = np.count_nonzero(region_map) / region_map.size
    if not boxes:
        return p, []
    # 元画像の座標の枠を，マップの大きさに合わせて縮める
    sx = region_map.shape[1] / img.shape[1]
    sy = region_map.shape[0] / img.shape[0]
    scaled = np.asarray(boxes, dtype=np.float64) * [sx, sy, sx, sy]
    return p, box_coverage(region_map, scaled).tolist()


def init_worker():
    """並列処理の各プロセスの準備（プロセスの並列と OpenCV 内部の並列が重ならないようにする）"""
    cv2.setNumThreads(1)


def measure(images, objects, args):
    """
    全画像を処理し，各物体に coverage（被覆率）を付ける．
    Returns: 画像ごとの p の配列
    """
    by_image = group_by_image(objects)
    cfg = {"box": tuple(args.box), "map_scale": args.map_scale,
           "map_method": args.map_method, "cgp_genome": args.cgp_genome}
    jobs = [(str(Path(args.img_dir) / im["file_name"]),
             [[o[k] for k in ("x", "y", "w", "h")] for o in by_image.get(im["id"], [])],
             cfg) for im in images]

    ratios = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as executor:
        for i, (im, result) in enumerate(zip(images, executor.map(process_image, jobs)), 1):
            if result is None:
                print(f"[スキップ] 画像を読めません: {im['file_name']}")
                continue
            p, coverages = result
            ratios.append(p)
            for obj, r in zip(by_image.get(im["id"], []), coverages):
                obj["coverage"] = r
            if i % 200 == 0 or i == len(images):
                print(f"処理 {i}/{len(images)} 枚")
    return np.array(ratios)


# =====================================================================
# 集計の表示とヒストグラム
# =====================================================================

def print_summary(objects, ratios):
    """マップ全体の白の割合と，グループごとの被覆率の表を表示する"""
    print(f"\n--- マップ全体の白の割合 p（{len(ratios)} 枚） ---")
    print(f"平均 {ratios.mean():.3f}, 中央値 {np.median(ratios):.3f}, "
          f"最小 {ratios.min():.3f}, 最大 {ratios.max():.3f}")

    print(f"\n--- 被覆率 r = 枠の中の白の割合（物体 {len(objects)} 個） ---")
    header = (["group", "n", "mean", "median", "r=0"]
              + [f"r>={t:g}" for t in RECALL_THRS] + ["r=1"])
    rows = []
    for label, objs in make_groups(objects):
        r = np.array([o["coverage"] for o in objs])
        values = [r.mean(), np.median(r), np.mean(r <= EPS)]
        values += [np.mean(r >= t - EPS) for t in RECALL_THRS]
        values.append(np.mean(r >= 1 - EPS))
        rows.append([label, len(objs)] + [f"{v:.3f}" for v in values])
    print_table(header, rows)


def save_histogram(objects, ratios, path, title, bins, ymax):
    """被覆率のヒストグラムを，サイズ区分ごとに色を分けた積み上げで保存する"""
    per_size = [[o["coverage"] for o in objects if o["size"] == s] for s in SIZE_NAMES]
    r = np.array([o["coverage"] for o in objects])
    fig, ax = plt.subplots(figsize=(8, 5))
    # 最後の区間には r = 1（全部白）の物体も入る
    ax.hist(per_size, bins=np.linspace(0, 1, bins + 1), stacked=True, label=list(SIZE_NAMES))
    ax.axvline(r.mean(), color="k", linestyle="--", linewidth=1, label=f"mean r = {r.mean():.3f}")
    ax.axvline(np.median(r), color="k", linestyle=":", linewidth=1, label=f"median r = {np.median(r):.3f}")
    ax.set_xlim(0, 1)
    if ymax is not None:   # 2つの手法のグラフで縦軸をそろえたいとき
        ax.set_ylim(0, ymax)
    # 日本語フォントが無い環境でも文字化けしないよう，図の中は英語にする
    ax.set_xlabel("coverage r (white ratio inside GT box)")
    ax.set_ylabel("count")
    ax.set_title(f"{title} (n={len(objects)}, mean white ratio of map p={ratios.mean():.3f})")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =====================================================================
# 本体
# =====================================================================

def parse_args():
    """コマンドライン引数を読む"""
    p = argparse.ArgumentParser(description="拡大／縮小マップが GT の枠をどれくらい白で覆っているかを測る")
    p.add_argument("--ann", required=True, help="元画像の座標の正解（COCO 形式 json）")
    p.add_argument("--img-dir", required=True, help="元画像のフォルダ")
    p.add_argument("--box", type=int, nargs=2, default=[800, 800], metavar=("W", "H"),
                   help="縮小の枠の大きさ（データセットを作ったときと同じ値）")
    add_map_args(p)   # --map-scale, --map-method, --cgp-genome（make_deformed_dataset.py と同じ）
    p.add_argument("--limit", type=int, default=None,
                   help="調べる画像の枚数（全体から等間隔に選ぶ．省略すると全部）")
    p.add_argument("--exclude-cgp-data", nargs="+", default=None, metavar="DIR",
                   help="CGP の前処理済みデータのフォルダ（例: data_ann/CGP/HERIDAL）．中の画像を除いて測る")
    p.add_argument("--workers", type=int, default=4, help="並列に動かすプロセスの数")
    p.add_argument("--bins", type=int, default=20, help="ヒストグラムの区間の数")
    p.add_argument("--ymax", type=float, default=None, help="ヒストグラムの縦軸の上限（省略すると自動）")
    p.add_argument("--out-dir", type=Path, required=True, help="ログとヒストグラムの保存先")
    args = p.parse_args()
    validate_map_args(args.map_method, args.map_scale, args.cgp_genome)
    return args


def load_cgp_image_names(data_dirs):
    """
    （変更: 追加）CGP の前処理済みデータ（<dir>/train, <dir>/val）に入っている画像の名前の集合を返す．
    cgp/prepare_data.py は，元の画像を "<データセット名>_<元の名前（拡張子なし）>.png" という名前で保存している．
    """
    names = set()
    for data_dir in map(Path, data_dirs or []):
        for split in ("train", "val"):
            names |= set(load_json(data_dir / split / "bboxes.json"))
    return names


def select_images(images, limit, exclude_names, dataset):
    """
    調べる画像を決める．limit があれば，似たフレームに偏らないよう全体から等間隔に選ぶ．
    exclude_names にある画像（CGP の学習・選択に使ったもの）は先に除く
    """
    images = sorted(images, key=lambda im: im["file_name"])
    if exclude_names:
        n_all = len(images)
        images = [im for im in images
                  if f"{dataset}_{Path(im['file_name']).stem}.png" not in exclude_names]
        n_removed = n_all - len(images)
        print(f"CGP に使った画像を除く: {n_removed} 枚（前処理済みデータの画像は {len(exclude_names)} 枚）")
        if n_removed != len(exclude_names):   # 名前の対応が崩れていると，除いたつもりで除けていない
            raise ValueError("除いた枚数が前処理済みデータの枚数と合いません．--ann と --exclude-cgp-data を確認してください")
    if limit is None or limit >= len(images):
        return images
    return [images[i] for i in np.linspace(0, len(images) - 1, limit).astype(int)]


def selftest():
    """被覆率の計算の動作確認．4x4 のマップの左半分だけが白いとき，手計算の値と比べる"""
    region_map = np.zeros((4, 4), np.uint8)
    region_map[:, :2] = 1
    boxes = [[0, 0, 2, 2],       # 全部白 → 1
             [2, 0, 2, 2],       # 全部黒 → 0
             [1, 1, 2, 2],       # 半分白 → 0.5
             [1.5, 0, 1, 1],     # 幅1のうち 0.5 が白 → 0.5
             [1.75, 0.5, 1, 1]]  # 幅1のうち 0.25 が白 → 0.25
    assert np.allclose(box_coverage(region_map, boxes), [1, 0, 0.5, 0.5, 0.25])
    print("動作確認 OK")


def main():
    args = parse_args()
    # ログを始める（以降の表示とエラーが coverage.log にも残る）
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(args.out_dir / "coverage.log", "a", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    print("=" * 70)
    print(f"開始: {time.strftime('%Y-%m-%d %H:%M:%S')}（コンテナの時刻）")
    print(f"コマンド: python {' '.join(sys.argv)}")
    print(describe_map_method(args.map_method, args.map_scale, args.cgp_genome))

    # データセット名は，前処理済みデータのフォルダ名（例: HERIDAL）と同じ
    exclude_names = load_cgp_image_names(args.exclude_cgp_data)
    dataset = Path(args.exclude_cgp_data[0]).name if args.exclude_cgp_data else None
    images = select_images(load_json(args.ann)["images"], args.limit, exclude_names, dataset)
    objects, _ = load_gt(args.ann)
    print(f"正解: {args.ann}（調べる画像 {len(images)} 枚）")

    ratios = measure(images, objects, args)
    objects = [o for o in objects if "coverage" in o]   # 調べた画像の物体だけにする
    if not objects:
        raise RuntimeError("調べた画像に物体がありません．--ann と --img-dir の組み合わせを確認してください")

    print_summary(objects, ratios)
    hist_path = args.out_dir / "coverage_hist.png"
    save_histogram(objects, ratios, hist_path, f"map: {args.map_method}", args.bins, args.ymax)
    print(f"\nヒストグラム: {hist_path}")
    print(f"ログ: {args.out_dir / 'coverage.log'}")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()