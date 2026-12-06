"""
以前に作った非一様縮小データセットに、折り返し（裏返り）などの集計を後から書き足すツール

背景
  make_deformed_dataset.py は、今は作成時に「裏返りのあった画像の枚数」などを
  {out-dir}/make_dataset.log に書く。それより前に作ったデータセットにはこの記録がないので、
  ここで後から計算して書き足す。

やること（1枚ごと）
  1. {out-dir}/settings.json から作成時の設定を読む
     （古い settings.json に edgemap_mode がないときは、当時の方式である binary とみなす）
  2. 元画像から、作成時と同じ関数（get_expand_region, nonuniform_resize）で変形を計算し直す。
     画像・正解・メッシュは保存しない（既存のデータには手を加えない）
  3. 折り返しの数（fmap.n_fold）、拡大・緩衝帯の割合を記録する
  4. 確認として、計算し直した画像と保存済みの PNG を比べる。
     差が大きい画像があれば、作成後にコードが変わっていて、記録が保存済みのデータと一致しない可能性がある
最後に
  - make_deformed_dataset.py と同じ形式の集計を {out-dir}/make_dataset.log に追記する
    （ログがなければ新しく作る。区切りに日時と実行コマンドが入る）
  - 画像ごとの値を {out-dir}/fold_record.csv に保存する（どの画像で折り返したかを後で分析するため）

【変更（箇所数の集計）】
  - 裏返りのあった画像の枚数に加え、裏返りの箇所数（画像ごとの fmap.n_fold）の
    合計・平均・中央値・最大をログに出すようにした（print_fold_stats）。
    全画像で見た値と、裏返りのあった画像だけで見た値の2通りを出す。
    print_fold_stats は make_deformed_dataset.py に置き、ここではそれを読み込んで使う
    （作成時と後から足したときで集計の形式をそろえるため）
    画像ごとの箇所数は、これまでどおり fold_record.csv の n_fold 列に入る

置き場所: projects/Edge_poisson_asap/tools/add_fold_record.py（make_deformed_dataset.py と同じ場所）
使い方（projects/Edge_poisson_asap/ で実行）:
  python tools/add_fold_record.py \
      --out-dir ../../data_ann/VisDrone_poisson_asap_mean3_3-05/val \
      --workers 4
  注意: settings.json の ann, img_dir は projects/Edge_poisson_asap/ から見た相対パスなので、
        そこで実行する。場所が変わっているときは --ann, --img-dir で上書きできる
  所要時間: 変形の計算は作成時と同じなので、作成時から画像の保存を除いた程度かかる
"""
import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

# tools/ から実行しても edge_poisson_asap パッケージを読み込めるよう、
# 1つ上（projects/Edge_poisson_asap/）を import の探索先に加える
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from edge_poisson_asap.make_expand_region import get_expand_region   # noqa: E402
from edge_poisson_asap.poisson_asap_image import nonuniform_resize    # noqa: E402
# ログの書き方は作成時と同じものを使う（このファイルと同じ tools/ にある）
# 裏返りの箇所数の集計も作成時と同じ関数を使い、形式をそろえる
from make_deformed_dataset import start_log, print_fold_stats         # noqa: E402

# 画像ごとの記録を保存するファイルの名前（out-dir の直下に置く）
RECORD_NAME = "fold_record.csv"
# 古い settings.json にない項目と、そのときに使う値（3段階マップを入れる前は2値だけだった）
OLD_DEFAULTS = {"edgemap_mode": "binary"}
# 変形を計算し直すのに必要な項目
REQUIRED_KEYS = ("ann", "img_dir", "box", "thresh", "scale_expand", "scale_shrink",
                 "w_target", "w_asap")

# 各ワーカー（並列処理のプロセス）が共有する設定。initializer で一度だけ入れる
_CFG = None


def _init_worker(cfg):
    global _CFG
    _CFG = cfg


def load_settings(args):
    """
    {out-dir}/settings.json を読み、変形を計算し直すための設定を返す。
    ない項目は OLD_DEFAULTS で補い、--ann, --img-dir が指定されていればそちらを使う。
    Returns: (設定の dict, 補った項目の名前のリスト)
    """
    path = os.path.join(args.out_dir, "settings.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"settings.json がありません: {path}（作成時の設定が分からないので計算できません）")
    with open(path) as f:
        settings = json.load(f)
    filled = [k for k in OLD_DEFAULTS if k not in settings]   # 補った項目（ログに残す）
    for k in filled:
        settings[k] = OLD_DEFAULTS[k]
    missing = [k for k in REQUIRED_KEYS if k not in settings]
    if missing:
        raise KeyError(f"settings.json に必要な項目がありません: {missing}")
    # 元データの場所が変わっているときのための上書き
    if args.ann:
        settings["ann"] = args.ann
    if args.img_dir:
        settings["img_dir"] = args.img_dir
    return settings, filled


def count_one(img_info):
    """
    1枚分の処理。作成時と同じ設定で変形を計算し直し、折り返しなどを数える。
    Returns: 画像ごとの記録（dict）
    """
    cfg = _CFG
    stem = os.path.splitext(img_info["file_name"])[0]   # 拡張子を除いた元画像の名前
    img = cv2.imread(os.path.join(cfg["img_dir"], img_info["file_name"]))   # BGR, uint8
    if img is None:
        raise FileNotFoundError(f"画像を読めません: {img_info['file_name']}")

    # マップ作成と非一様縮小（make_deformed_dataset.py の process_one と同じ呼び方）
    region_map = get_expand_region(img, stem, show_img=False, edgemap_mode=cfg["edgemap_mode"])
    warped, fmap, _ = nonuniform_resize(
        img, region_map, tuple(cfg["box"]), thresh=cfg["thresh"],
        scale_expand=cfg["scale_expand"], scale_shrink=cfg["scale_shrink"],
        w_target=cfg["w_target"], w_asap=cfg["w_asap"])

    rec = {"file_name": stem + ".png",
           "n_fold": int(fmap.n_fold),                          # その画像で裏返った数
           "expand": float(np.mean(region_map == 1)),           # 元画像のマップで拡大の割合
           "buffer": float(np.mean(region_map == 0.5))}         # 同じく緩衝帯の割合（2値なら 0）

    # 確認: 計算し直した画像が保存済みの PNG と同じか（-1 は比べられなかったことを表す）
    if cfg["check_image"]:
        saved = cv2.imread(os.path.join(cfg["out_dir"], "images", stem + ".png"))
        if saved is None or saved.shape != warped.shape:
            rec["img_diff"] = -1      # PNG がない、または大きさが違う
        else:
            rec["img_diff"] = int(np.abs(saved.astype(np.int16) - warped.astype(np.int16)).max())
    return rec


def count_small_boxes(out_dir):
    """
    保存済みの annotations.json から、変形後に幅か高さが1画素未満のボックスを数える
    （作成時のログの集計と同じ条件。変形を計算し直さなくても分かる）
    """
    with open(os.path.join(out_dir, "annotations.json")) as f:
        anns = json.load(f)["annotations"]
    return sum(1 for a in anns if a["bbox"][2] < 1 or a["bbox"][3] < 1)


def save_records(out_dir, records):
    """画像ごとの記録を {out_dir}/fold_record.csv に保存する（同じ名前のファイルは上書き）"""
    path = os.path.join(out_dir, RECORD_NAME)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda r: r["file_name"]))
    return path


def print_summary(records, n_small, diff_tol):
    """make_deformed_dataset.py の最後と同じ形式で集計を出す（ログにも残る）"""
    print(f"集計（後から計算）: {len(records)} 枚")
    for key, label in (("expand", "拡大領域"), ("buffer", "緩衝帯")):
        ratio = np.array([r[key] for r in records])   # 画像ごとの割合
        print(f"  {label}の割合: 平均 {ratio.mean() * 100:.1f}%（最小 {ratio.min() * 100:.1f}%, "
              f"最大 {ratio.max() * 100:.1f}%）")
    print(f"  裏返りのあった画像: {sum(r['n_fold'] > 0 for r in records)} 枚")
    # 変更: 枚数だけでは差が見えにくいので、1枚あたりの裏返りの箇所数（fmap.n_fold）も出す
    print_fold_stats(np.array([r["n_fold"] for r in records]))
    if n_small is not None:
        print(f"  変形後に幅か高さが1画素未満のボックス: {n_small} 個"
              f"（mmdet の学習では読み込み時に除外される）")
    # 確認の結果（保存済みの画像と一致しなければ、上の値は保存済みのデータのものとは限らない）
    if "img_diff" in records[0]:
        diffs = np.array([r["img_diff"] for r in records])
        n_bad = int(np.sum((diffs < 0) | (diffs > diff_tol)))
        print(f"  確認: 保存済みの画像との差が {diff_tol} を超えた（または比べられなかった）画像: {n_bad} 枚"
              f"（差の最大 {diffs.max()}）")
        if n_bad > 0:
            print("  注意: 作成後にコードか設定が変わった可能性がある。上の値は保存済みのデータと一致しないかもしれない")


def parse_args():
    """コマンドライン引数を読む"""
    parser = argparse.ArgumentParser(description="既存の非一様縮小データセットに折り返しなどの記録を書き足す")
    parser.add_argument("--out-dir", required=True,
                        help="記録を足すデータセット（settings.json, images/, annotations.json がある場所）")
    parser.add_argument("--ann", default=None, help="元の json（settings.json の値を上書きするとき）")
    parser.add_argument("--img-dir", default=None, help="元画像のフォルダ（settings.json の値を上書きするとき）")
    parser.add_argument("--workers", type=int, default=1,
                        help="並列プロセス数。1プロセスあたり分解に約4〜8GBのメモリを使う")
    parser.add_argument("--limit", type=int, default=None, help="試しに先頭の何枚だけ処理する（記録は保存しない）")
    parser.add_argument("--no-check-image", action="store_true",
                        help="保存済みの PNG との比較を省く（少し速くなる）")
    parser.add_argument("--diff-tol", type=int, default=1,
                        help="保存済みの PNG と画素値がこれより大きく違えば「一致しない」とする")
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.isdir(args.out_dir):
        raise FileNotFoundError(f"データセットのフォルダがありません: {args.out_dir}")
    # 作成時と同じログファイルに追記する（区切りの日時とコマンドが入る）
    log_path = start_log(args.out_dir)
    print("既存のデータセットに、折り返しなどの記録を後から書き足す（add_fold_record.py）")

    settings, filled = load_settings(args)
    if filled:
        print(f"settings.json になかったので補った項目: { {k: settings[k] for k in filled} }")
    print(f"マップの作り方: edgemap_mode={settings['edgemap_mode']}, 出力の大きさ: {settings['box']}, "
          f"拡大 {settings['scale_expand']}, 縮小 {settings['scale_shrink']}, "
          f"w_target {settings['w_target']}, w_asap {settings['w_asap']}")

    with open(settings["ann"]) as f:
        images = json.load(f)["images"]
    images = images[:args.limit] if args.limit else images
    # 同じ大きさの画像を続けて処理すると、行列の分解の作り直しが減る（作成時と同じ並べ方）
    images = sorted(images, key=lambda im: (im["height"], im["width"], im["id"]))

    cfg = {"img_dir": settings["img_dir"], "out_dir": args.out_dir, "box": settings["box"],
           "edgemap_mode": settings["edgemap_mode"], "thresh": settings["thresh"],
           "scale_expand": settings["scale_expand"], "scale_shrink": settings["scale_shrink"],
           "w_target": settings["w_target"], "w_asap": settings["w_asap"],
           "check_image": not args.no_check_image}

    records = []
    t0 = time.perf_counter()
    with Pool(args.workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        for n, rec in enumerate(pool.imap(count_one, images, chunksize=4), 1):
            records.append(rec)
            if n % 100 == 0 or n == len(images):
                print(f"{n}/{len(images)} 枚, 経過 {time.perf_counter() - t0:.0f}s", flush=True)

    # 一部だけ（--limit）のときは、画像の枚数がそろわないのでボックスの集計と保存はしない
    n_small = count_small_boxes(args.out_dir) if args.limit is None else None
    print_summary(records, n_small, args.diff_tol)
    if args.limit is None:
        print(f"画像ごとの記録: {save_records(args.out_dir, records)}")
    else:
        print("--limit 指定なので、画像ごとの記録は保存しない")
    print(f"終了: {time.strftime('%Y-%m-%d %H:%M:%S')}（UTC）, 合計 {time.perf_counter() - t0:.0f}s")
    print(f"ログ: {log_path}")


if __name__ == "__main__":
    main()