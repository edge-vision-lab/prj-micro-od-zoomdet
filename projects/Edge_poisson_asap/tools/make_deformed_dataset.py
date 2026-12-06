"""
非一様縮小（ポアソン＋ASAP）したデータセットを事前に作るツール

やること（1枚ごと）
  1. 元画像を読み、get_expand_region でマップを作る（make_expand_region.py）
  2. nonuniform_resize で非一様縮小した画像（内容サイズ）を作り、PNG で保存する
     （JPEG で保存し直すと圧縮の劣化が加わり、一様縮小と条件がずれるので可逆の PNG にする）
  3. 正解ボックスを順写像で変形後の座標に変換する
     （ボックスの作り方は --bbox-mode, --bbox-n-per-side。box_transform.py の「ボックスの作り方」を参照）
  4. --save-mesh を付けたときは、変形後のノード位置 dst と逆写像 map_x, map_y を保存する
     （評価で検出結果を元画像の座標に戻すときに使う。val だけでよい。
      逆写像も保存しておくと評価のたびに計算しなくて済む。val 548 枚で 1〜2GB 程度の見込み）
最後に、元の json と同じ形式で、画像の大きさとボックスを書き換えた json を保存する。
作成時の設定（ボックスの作り方 bbox_mode, bbox_n_per_side を含む）は settings.json に残す。
評価・描画のツールは、既定でこの settings.json の方式で検出を元の座標へ戻す。

置き場所: projects/Edge_poisson_asap/tools/make_deformed_dataset.py
使い方（projects/Edge_poisson_asap/ で実行）:
  python tools/make_deformed_dataset.py \
      --ann ../../data_ann/VisDrone/my_val.json \
      --img-dir ../../data/VisDrone/VisDrone2019-DET-val/images \
      --out-dir ../../data_ann/VisDrone_poisson_asap/val \
      --bbox-mode mean --bbox-n-per-side 3 \
      --save-mesh
  出力:
    {out-dir}/images/{元の名前}.png    非一様縮小した画像
    {out-dir}/annotations.json         変形後の座標の正解
    {out-dir}/meshes/{元の名前}.npz     変形後のノード位置と逆写像（--save-mesh のとき）
    {out-dir}/settings.json            作成時の設定（あとで条件を確認するため）
    {out-dir}/make_dataset.log         画面に出した内容（進み具合・集計・エラー）の記録
  注意: --box は出力の大きさ（W H）、--bbox-* はボックスの作り方で、別のもの

【変更（ログの保存）】
  - 画面に出す内容（標準出力と標準エラー）を、そのまま {out-dir}/make_dataset.log にも書くようにした。
    同じ out-dir で作り直したときは、前の記録を消さずに後ろへ追記する（区切りに日時と実行コマンドを書く）。
    途中でエラーで止まった場合も、そこまでの内容とエラーの内容が残る。

【変更（3段階マップ対応）】
  - --edgemap-mode {binary, three} を追加し、get_expand_region に渡すようにした（既定 binary = 以前と同じ）。
    settings.json には vars(args) をそのまま書くので edgemap_mode も自動で残る。
    （bbox の --bbox-mode と区別しやすいよう、--mode ではなく --edgemap-mode にした）
  - ログの「拡大領域の割合」を、拡大と緩衝帯に分けて集計するようにした
    （以前の region_map.mean() だと 0.5 が半分として数えられるため）。
  - 3段階で作るときは、--out-dir の名前に edgemap-mode が分かる語を入れておくと取り違えにくい

【変更（裏返りの箇所数の集計）】
  - 裏返りのあった画像の枚数に加え、裏返りの箇所数（画像ごとの fmap.n_fold）の
    合計・平均・中央値・最大をログに出すようにした（print_fold_stats）。
    全画像で見た値と、裏返りのあった画像だけで見た値の2通りを出す。
  - print_fold_stats は、後から記録を足す tools/add_fold_record.py でも同じものを使う
    （集計の形式を作成時と後から足したときでそろえるため）
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

# tools/ から実行しても edge_poisson_asap パッケージを読み込めるよう、
# 1つ上（projects/Edge_poisson_asap/）を import の探索先に加える
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from edge_poisson_asap.make_expand_region import get_expand_region   # noqa: E402
from edge_poisson_asap.poisson_asap_image import nonuniform_resize, EDGEMAP_MODES   # noqa: E402
from edge_poisson_asap.box_transform import forward_bbox               # noqa: E402
from edge_poisson_asap.box_method import add_box_args                  # noqa: E402

# ログファイルの名前（out-dir の直下に置く）
LOG_NAME = "make_dataset.log"


class Tee:
    """
    書き込まれた文字列を、元の出力先（画面）とログファイルの両方に書くもの。
    sys.stdout / sys.stderr をこれに差し替えると、print もエラー表示もログに残る。
    """

    def __init__(self, stream, log_file):
        self.stream = stream        # 元の出力先（sys.stdout または sys.stderr）
        self.log_file = log_file    # 開いたログファイル（stdout と stderr で共有）

    def write(self, text):
        self.stream.write(text)
        self.log_file.write(text)
        self.log_file.flush()       # 途中で止まっても、そこまでの内容が残るようにすぐ書き出す

    def flush(self):
        self.stream.flush()
        self.log_file.flush()


def start_log(out_dir):
    """
    画面への出力を {out_dir}/make_dataset.log にも書くようにする。
    追記モードで開き、最初に日時と実行したコマンドを区切りとして書く。
    Returns: ログファイルのパス
    """
    log_path = os.path.join(out_dir, LOG_NAME)
    log_file = open(log_path, "a", encoding="utf-8")   # プログラム終了まで開いたままにする
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    # 区切り（研究環境の時刻は UTC なので、そのことも書いておく）
    print("=" * 70)
    print(f"開始: {time.strftime('%Y-%m-%d %H:%M:%S')}（コンテナの時刻。UTC）")
    print(f"コマンド: python {' '.join(sys.argv)}")
    return log_path


def print_fold_stats(n_fold):
    """
    （変更: 追加）裏返りの箇所数（画像ごとの fmap.n_fold）の合計・平均・中央値・最大を出す。
    全画像で見た値と、裏返りのあった画像だけで見た値の2通り
    （全画像で見ると、裏返りのない画像の 0 が多く中央値がほぼ 0 になるため）
    n_fold: 画像ごとの箇所数の配列
    """
    print(f"  裏返りの箇所数: 合計 {int(n_fold.sum())} 箇所")
    folded = n_fold[n_fold > 0]   # 裏返りのあった画像だけ
    for label, values in (("全画像", n_fold), ("裏返りのあった画像のみ", folded)):
        if len(values) == 0:
            print(f"    {label}: 該当なし")
            continue
        print(f"    {label}（{len(values)} 枚）: 平均 {values.mean():.1f}, "
              f"中央値 {np.median(values):.1f}, 最大 {int(values.max())} 箇所/枚")


# 各ワーカー（並列処理のプロセス）が共有する設定。initializer で一度だけ入れる
_CFG = None


def _init_worker(cfg):
    global _CFG
    _CFG = cfg


def process_one(job):
    """
    1枚分の処理。job = (画像情報 dict, その画像の正解のリスト)
    Returns: (新しい画像情報, 新しい正解のリスト, ログ用の情報)
    """
    img_info, anns = job
    cfg = _CFG
    stem = os.path.splitext(img_info["file_name"])[0]   # 拡張子を除いた元画像の名前
    img = cv2.imread(os.path.join(cfg["img_dir"], img_info["file_name"]))   # BGR, uint8
    if img is None:
        raise FileNotFoundError(f"画像を読めません: {img_info['file_name']}")

    # 1. マップ作成（確認用の画像は保存しない）
    #    変更: --edgemap-mode で指定したマップの作り方（2値 / 3段階）を渡す
    region_map = get_expand_region(img, stem, show_img=False, edgemap_mode=cfg["edgemap_mode"])
    # 2. 非一様縮小
    warped, fmap, (map_x, map_y) = nonuniform_resize(
        img, region_map, tuple(cfg["box"]), thresh=cfg["thresh"],
        scale_expand=cfg["scale_expand"], scale_shrink=cfg["scale_shrink"],
        w_target=cfg["w_target"], w_asap=cfg["w_asap"])
    cv2.imwrite(os.path.join(cfg["out_dir"], "images", stem + ".png"), warped)

    # 3. 正解ボックスを変形後の座標へ（作り方は引数で指定したもの。settings.json にも残る）
    new_anns = []
    if anns:
        new_boxes = forward_bbox([a["bbox"] for a in anns], fmap,
                                 cfg["bbox_mode"], cfg["bbox_n_per_side"])
        for a, b in zip(anns, new_boxes):
            na = dict(a)                                   # 他の項目（ignore など）はそのまま
            na["bbox"] = [round(float(v), 2) for v in b]
            na["area"] = round(float(b[2] * b[3]), 2)      # 学習時の判定用。評価は元画像の座標で行う
            new_anns.append(na)

    # 4. 評価用にノード位置と逆写像を保存（float32 で十分な精度。圧縮して保存）
    if cfg["save_mesh"]:
        np.savez_compressed(os.path.join(cfg["out_dir"], "meshes", stem + ".npz"),
                            dst=fmap.dst.astype(np.float32),
                            map_x=map_x.astype(np.float32), map_y=map_y.astype(np.float32),
                            in_size=np.array(fmap.in_size), content_size=np.array(fmap.content_size))

    new_info = dict(img_info)
    new_info["file_name"] = stem + ".png"
    new_info["height"], new_info["width"] = warped.shape[:2]
    # 元画像の大きさも残しておく（評価で元の座標に戻すときに使う）
    new_info["orig_height"], new_info["orig_width"] = img.shape[:2]
    # 変更: 拡大と緩衝帯の割合を分けて記録する（元画像のマップでの割合）
    log = {"expand": float(np.mean(region_map == 1)), "buffer": float(np.mean(region_map == 0.5)),
           "n_fold": fmap.n_fold,
           "n_small": int(sum(1 for a in new_anns if a["bbox"][2] < 1 or a["bbox"][3] < 1))}
    return new_info, new_anns, log


def parse_args():
    """コマンドライン引数を読む（main が長くならないよう分けた）"""
    parser = argparse.ArgumentParser(description="非一様縮小したデータセットを事前に作る")
    parser.add_argument("--ann", required=True, help="元の COCO 形式の json")
    parser.add_argument("--img-dir", required=True, help="元画像のフォルダ")
    parser.add_argument("--out-dir", required=True, help="保存先（元データとは別の書き込める場所）")
    parser.add_argument("--box", type=int, nargs=2, default=[800, 800], metavar=("W", "H"),
                        help="出力の大きさ（ボックスの作り方ではない）")
    # マップの作り方（変更: 追加）。binary: 0/1 の2値（既定、以前と同じ）、three: 0/0.5/1 の3段階
    parser.add_argument("--edgemap-mode", choices=EDGEMAP_MODES, default="binary",
                        help="マップの作り方。binary: 2値（既定）、three: 3段階（緩衝帯あり）")
    parser.add_argument("--thresh", type=float, default=0.5)
    parser.add_argument("--scale-expand", type=float, default=2.0)
    parser.add_argument("--scale-shrink", type=float, default=0.5)
    parser.add_argument("--w-target", type=float, default=1.0)
    parser.add_argument("--w-asap", type=float, default=1.0)
    # 正解ボックスの作り方（--bbox-mode, --bbox-n-per-side）。正解を作る側なので既定値を持たせる
    add_box_args(parser, from_settings=False)
    parser.add_argument("--save-mesh", action="store_true", help="評価用にノード位置を保存（val 用）")
    parser.add_argument("--workers", type=int, default=1,
                        help="並列プロセス数。1プロセスあたり分解に約4〜8GBのメモリを使う")
    parser.add_argument("--limit", type=int, default=None, help="試しに先頭の何枚だけ処理する")
    return parser.parse_args()


def main():
    args = parse_args()

    # 変更: ログを残すため、表示より先に保存先を作ってログを開始する
    os.makedirs(os.path.join(args.out_dir, "images"), exist_ok=True)
    if args.save_mesh:
        os.makedirs(os.path.join(args.out_dir, "meshes"), exist_ok=True)
    log_path = start_log(args.out_dir)

    # 変更: マップの作り方（--edgemap-mode）も最初に出す
    print(f"マップの作り方: edgemap_mode={args.edgemap_mode}")
    print(f"正解ボックスの作り方: mode={args.bbox_mode}, n_per_side={args.bbox_n_per_side}")

    with open(args.ann) as f:
        coco = json.load(f)
    anns_by_img = defaultdict(list)                # 画像 id -> その画像の正解
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    images = coco["images"][:args.limit] if args.limit else coco["images"]
    # 同じ大きさの画像を続けて処理すると、行列の分解の作り直しが減る
    images = sorted(images, key=lambda im: (im["height"], im["width"], im["id"]))
    jobs = [(im, anns_by_img[im["id"]]) for im in images]

    cfg = {"img_dir": args.img_dir, "out_dir": args.out_dir, "box": args.box, "edgemap_mode": args.edgemap_mode,
           "thresh": args.thresh, "scale_expand": args.scale_expand,
           "scale_shrink": args.scale_shrink, "w_target": args.w_target,
           "w_asap": args.w_asap, "save_mesh": args.save_mesh,
           "bbox_mode": args.bbox_mode, "bbox_n_per_side": args.bbox_n_per_side}

    new_images, new_anns, logs = [], [], []
    t0 = time.perf_counter()
    with Pool(args.workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        for n, (info, anns, log) in enumerate(pool.imap(process_one, jobs, chunksize=4), 1):
            new_images.append(info)
            new_anns.extend(anns)
            logs.append(log)
            if n % 100 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} 枚, 経過 {time.perf_counter() - t0:.0f}s", flush=True)

    # 元の json の構成を保ち、images と annotations だけ差し替える
    out = dict(coco)
    out["images"] = sorted(new_images, key=lambda im: im["id"])
    out["annotations"] = sorted(new_anns, key=lambda a: a["id"])
    with open(os.path.join(args.out_dir, "annotations.json"), "w") as f:
        json.dump(out, f)
    # 引数をすべて残す（bbox_mode, bbox_n_per_side も入る。評価・描画のツールがこれを読む）
    with open(os.path.join(args.out_dir, "settings.json"), "w") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    print(f"完了: {len(new_images)} 枚, ボックス {len(new_anns)} 個")
    # 変更: 拡大と緩衝帯の割合を分けて出す（2値のときは緩衝帯は 0%）
    for key, label in (("expand", "拡大領域"), ("buffer", "緩衝帯")):
        ratio = np.array([lg[key] for lg in logs])   # 画像ごとの割合
        print(f"  {label}の割合: 平均 {ratio.mean() * 100:.1f}%（最小 {ratio.min() * 100:.1f}%, "
              f"最大 {ratio.max() * 100:.1f}%）")
    print(f"  裏返りのあった画像: {sum(lg['n_fold'] > 0 for lg in logs)} 枚")
    # 変更: 枚数だけでは差が見えにくいので、1枚あたりの裏返りの箇所数も出す
    print_fold_stats(np.array([lg["n_fold"] for lg in logs]))
    print(f"  変形後に幅か高さが1画素未満のボックス: {sum(lg['n_small'] for lg in logs)} 個"
          f"（mmdet の学習では読み込み時に除外される）")
    print(f"終了: {time.strftime('%Y-%m-%d %H:%M:%S')}（UTC）, 合計 {time.perf_counter() - t0:.0f}s")
    print(f"ログ: {log_path}")


if __name__ == "__main__":
    main()