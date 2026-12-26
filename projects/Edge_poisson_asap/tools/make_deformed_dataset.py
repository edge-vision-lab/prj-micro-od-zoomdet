"""
非一様縮小（ポアソン＋ASAP）したデータセットを事前に作るツール

やること（1枚ごと）
  1. 元画像を読み、get_region_map でマップを作る（中で make_expand_region.get_expand_region を呼ぶ）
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
  注意: --box は出力の大きさ（W H）、--bbox-* はボックスの作り方で、別のもの

【ログ】
  - 画面に出す内容を {out-dir}/make_dataset.log にも書く（追記。3段階マップのブランチと同じ仕組み）

【変更（画像ごとの拡大率の削除）】
  画像ごとに拡大率を変える処理（--adaptive-expand, --expand-min, --expand-max）と、その記録
  （annotations.json の scale_expand・expand_ratio、per_image.csv、拡大率の分布の表示）を削除した。
  拡大率は全画像 --scale-expand で固定。make_dataset.log はそのまま残す。

【変更（マップを作る画像の大きさ）】
  - --map-scale を付けると、元画像を「内容サイズ × map_scale」に縮めてからマップを作る
    （poisson_asap_image.get_region_map。1.0 = 一様縮小した画像と同じ大きさ）。
    付けなければ、これまでどおり元画像からマップを作る。
    remap は常に元画像から読み取るので、変わるのはマップ（どこを拡大・縮小するか）だけ。
  - settings.json に map_scale が残る（引数をすべて残しているため）
  - 画像ごとにマップを作った大きさを annotations.json の画像情報（map_height, map_width）に残す
  使い方の例:
    python tools/make_deformed_dataset.py ... --map-scale 1.0

【変更（CGP のマップ）】
  - --map-method cgp --cgp-genome 遺伝子JSON を付けると、マップを CGP で求めた前処理手順で作る
    （poisson_asap_image.get_region_map -> cgp/expand_region_cgp.get_expand_region_cgp）。
    マップを作る解像度は遺伝子JSONの設定で決まるので、--map-scale は付けない（付けるとエラー）。
    付けなければ、これまでどおりエッジ処理（--map-method edge が既定）。
  - 使った遺伝子JSONを {out-dir}/cgp_genome.json にコピーし、処理手順をログに書く
    （元の遺伝子JSONが後で上書きされても、データセットのフォルダだけで条件を追えるように）
  - settings.json に map_method, cgp_genome が残る（引数をすべて残しているため）
  使い方の例:
    python tools/make_deformed_dataset.py ... --map-method cgp \
        --cgp-genome ../../work_dirs/CGP/<出力先>/best_val_genome.json

【変更（手順5 の解き方の切り替え）】
  - --solver weighted を付けると、ポアソン＋ASAP の代わりに重み付きポアソン＋追い越し禁止・4隅外積の
    制約で変形する（weighted/solver.py）。重みは --w-expand, --w-shrink, --w-mix、
    制約は --constraint など（poisson_asap_image.add_solver_args を参照）。
    付けなければ、これまでどおりポアソン＋ASAP（--solver asap が既定）。
  - settings.json に solver と weighted 用の引数が残る（引数をすべて残しているため。
    指定しなかった weighted 用の引数は null になる。実際に使った値は make_dataset.log の「解き方」の行）
  - weighted のときは、最後まで制約を満たせなかった箇所のある画像の枚数と、1枚あたりの時間をログに出す
  - weighted は画像ごとに行列を分解し直す（800x600 で約3秒・約0.5GB）。asap のような分解の使い回しはない。
    制約を解き直す時間は画像と重みによって大きく変わる（ダミーのマップで、重み均一なら約20秒、
    --w-expand 10 なら約3分）。--workers を増やして並列にするとよい

【変更（スレッドの奪い合いの対策）】
  numpy/scipy（OpenBLAS）・OpenCV・Clarabel は、何も指定しないとそれぞれ PC の全コアぶんの
  スレッドを立てる。--workers で複数のプロセスを並列に動かすと、プロセス数 x コア数のスレッドが
  コアを奪い合い、1枚あたりが10倍以上遅くなった（研究室PC、--solver weighted、12並列）。
  並列はプロセスの数（--workers）で行うので、各プロセスのスレッドを1本にする:
    - numpy/scipy など: 環境変数 OMP_NUM_THREADS などを、numpy を読み込む前に 1 にする
      （シェルで別の値を設定してあれば、そちらを優先する）
    - OpenCV: cv2.setNumThreads(1)（親プロセスと、各作業用プロセスの初期化 _init_worker で）
    - Clarabel: weighted/constraints.py の CLARABEL_MAX_THREADS = 1

【変更（拡大領域の割合 p）】
  画像ごとに、マップの 1（拡大）の画素の割合 p を求め、最後に平均・中央値・最小・最大をログに出す
  （エッジマップと CGP マップを比べるため）。p はマップを作った大きさ（map_height, map_width）での値。

【変更（画像ごとの p の記録を復活）】
  「画像ごとの拡大率の削除」のときに一緒に消えていた、画像ごとの p の記録を戻した。
  - annotations.json の画像情報に expand_ratio（p、小数4桁）を入れる（以前と同じ名前）
  - {out-dir}/per_image.csv に、画像ごとの p と裏返りの箇所数を書く
    （--solver weighted のときは、最後まで制約を満たせなかった箇所の数と変形の時間も書く）
  拡大率（scale_expand）は全画像固定のままなので、以前あった scale_expand の列・項目は戻していない。
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

# 変更: 各プロセスの計算用スレッドを1本にする（numpy などを読み込む前に設定しないと効かない）。
# シェルで値を設定してあればそちらを優先する（setdefault）。理由は冒頭の【スレッドの奪い合いの対策】
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import cv2          # noqa: E402（上の環境変数の設定より後に読み込む必要がある）
import numpy as np  # noqa: E402

cv2.setNumThreads(1)   # 変更: OpenCV のスレッドも1本に（親プロセスの分。作業用プロセスは _init_worker でも設定）

# tools/ から実行しても edge_poisson_asap パッケージを読み込めるよう、
# 1つ上（projects/Edge_poisson_asap/）を import の探索先に加える
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 変更: マップは get_expand_region を直接呼ばず、get_region_map 経由で作る
#       （--map-scale の大きさまで縮めてから get_expand_region を呼ぶ）
from edge_poisson_asap.poisson_asap_image import nonuniform_resize    # noqa: E402
# 変更: マップの作り方の切り替え（validate_map_args, describe_map_method）も読み込む
from edge_poisson_asap.poisson_asap_image import (add_map_args, describe_map_method,  # noqa: E402
                                                  get_region_map, validate_map_args)
# 変更: 手順5 の解き方（--solver）の引数とその確認
from edge_poisson_asap.poisson_asap_image import (add_solver_args, validate_solver_args,  # noqa: E402
                                                  solver_kwargs, describe_solver)
from edge_poisson_asap.box_transform import forward_bbox               # noqa: E402
from edge_poisson_asap.box_method import add_box_args                  # noqa: E402

# ログのファイル名（out-dir の直下に置く）
LOG_NAME = "make_dataset.log"
# 変更: 画像ごとの記録（p など）の CSV のファイル名（out-dir の直下に置く）
PER_IMAGE_CSV = "per_image.csv"
# 変更: CGP のときに遺伝子JSONをコピーする先のファイル名（out-dir の直下に置く）
CGP_GENOME_COPY = "cgp_genome.json"

# 各ワーカー（並列処理のプロセス）が共有する設定。initializer で一度だけ入れる
_CFG = None


class Tee:
    """
    （変更: 3段階マップのブランチから移植）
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
    （変更: 3段階マップのブランチから移植）
    画面への出力を {out_dir}/make_dataset.log にも書くようにする。
    追記モードで開き、最初に日時と実行したコマンドを区切りとして書く。
    Returns: ログファイルのパス
    """
    log_path = os.path.join(out_dir, LOG_NAME)
    log_file = open(log_path, "a", encoding="utf-8")   # プログラム終了まで開いたままにする
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    print("=" * 70)
    print(f"開始: {time.strftime('%Y-%m-%d %H:%M:%S')}（コンテナの時刻。UTC）")
    print(f"コマンド: python {' '.join(sys.argv)}")
    return log_path


def _init_worker(cfg):
    global _CFG
    _CFG = cfg
    cv2.setNumThreads(1)   # 変更: 作業用プロセスでも OpenCV のスレッドを1本にする（奪い合いの対策）


def print_fold_stats(n_fold):
    """
    裏返りの箇所数（画像ごとの fmap.n_fold）の合計・平均・中央値・最大を出す。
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
        

def print_expand_ratio_stats(ratios):
    """
    （変更: 追加）拡大領域の割合 p（画像ごと）の平均・中央値・最小・最大を出す。
    エッジマップと CGP マップを比べるため。
    ratios: 画像ごとの p の配列
    """
    if len(ratios) == 0:
        print("  拡大領域の割合 p: 該当なし")
        return
    print(f"  拡大領域の割合 p（マップの 1 の画素の割合、{len(ratios)} 枚）: "
          f"平均 {ratios.mean():.3f}, 中央値 {np.median(ratios):.3f}, "
          f"最小 {ratios.min():.3f}, 最大 {ratios.max():.3f}")


def print_solver_stats(logs):
    """
    （変更: 追加）--solver weighted のときの制約の記録をまとめて出す（asap なら何もしない）。
      - 最後まで制約を満たせなかった箇所のある画像の枚数（0 枚が正常）
      - 1枚あたりの変形の時間（制約なしで解く時間 + 制約を解き直す時間）の平均・最大
    """
    infos = [lg["solve_info"] for lg in logs if lg["solve_info"] is not None]
    if not infos:
        return
    n_left = sum(1 for info in infos if info["n_bad_after"] > 0)
    times = np.array([info["time_unconstrained"] + info["time_constrained"] for info in infos])
    print(f"  制約: 最後まで満たせなかった箇所のある画像 {n_left} 枚"
          f"（箇所の合計 {sum(info['n_bad_after'] for info in infos)}）")
    print(f"  変形の時間（制約なし + 制約の解き直し）: 平均 {times.mean():.1f}s, 最大 {times.max():.1f}s /枚")


def write_per_image_csv(path, logs):
    """
    （変更: 復活）画像ごとの p（拡大領域の割合）と裏返りの箇所数を CSV に書く。
    --solver weighted のときは、最後まで制約を満たせなかった箇所の数と変形の時間の列も足す。
    logs: process_one が返すログ用の情報のリスト
    """
    weighted = any(lg["solve_info"] is not None for lg in logs)
    header = ["image_id", "file_name", "expand_ratio", "n_fold"]
    if weighted:
        header += ["n_bad_after", "solve_time"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for lg in sorted(logs, key=lambda lg: lg["image_id"]):   # 画像 id の順に並べる
            row = [lg["image_id"], lg["file_name"], f"{lg['expand_ratio']:.4f}", lg["n_fold"]]
            if weighted:
                info = lg["solve_info"]
                row += [info["n_bad_after"],
                        f"{info['time_unconstrained'] + info['time_constrained']:.2f}"]
            writer.writerow(row)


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
    #    変更: --map-scale の大きさまで縮めた画像から作る（None なら元画像から。これまでと同じ）
    #    変更: --map-method cgp なら遺伝子JSONの手順・解像度で作る
    region_map = get_region_map(img, tuple(cfg["box"]), cfg["map_scale"], stem, show_img=False,
                                map_method=cfg["map_method"], cgp_genome=cfg["cgp_genome"])
    # 2. 非一様縮小
    warped, fmap, (map_x, map_y) = nonuniform_resize(
        img, region_map, tuple(cfg["box"]), thresh=cfg["thresh"],
        scale_expand=cfg["scale_expand"], scale_shrink=cfg["scale_shrink"],
        w_target=cfg["w_target"], w_asap=cfg["w_asap"],
        **cfg["solver_kw"])   # 変更: 手順5 の解き方（solver, weighted_opts）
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
    # 変更: マップを作った大きさを残す（--map-scale の確認用）
    new_info["map_height"], new_info["map_width"] = region_map.shape[:2]
    # 変更: 拡大領域の割合 p（0/1 でも 0/255 でも数えられるよう 0 以外の画素の割合にする）
    expand_ratio = float(np.count_nonzero(region_map) / region_map.size)
    new_info["expand_ratio"] = round(expand_ratio, 4)   # 変更: 復活（annotations.json に画像ごとに残す）
    log = {"image_id": img_info["id"], "file_name": img_info["file_name"], "n_fold": fmap.n_fold,
           "n_small": int(sum(1 for a in new_anns if a["bbox"][2] < 1 or a["bbox"][3] < 1)),
           # 変更: 拡大領域の割合 p（上で求めたもの）
           "expand_ratio": expand_ratio,
           # 変更: weighted の制約の記録（asap なら None）
           "solve_info": fmap.solve_info}
    return new_info, new_anns, log


def parse_args():
    """コマンドライン引数を読む（main が長くならないよう分けた）"""
    parser = argparse.ArgumentParser(description="非一様縮小したデータセットを事前に作る")
    parser.add_argument("--ann", required=True, help="元の COCO 形式の json")
    parser.add_argument("--img-dir", required=True, help="元画像のフォルダ")
    parser.add_argument("--out-dir", required=True, help="保存先（元データとは別の書き込める場所）")
    parser.add_argument("--box", type=int, nargs=2, default=[800, 800], metavar=("W", "H"),
                        help="出力の大きさ（ボックスの作り方ではない）")
    parser.add_argument("--thresh", type=float, default=0.5)
    parser.add_argument("--scale-expand", type=float, default=2.0)
    parser.add_argument("--scale-shrink", type=float, default=0.5)
    parser.add_argument("--w-target", type=float, default=1.0)
    parser.add_argument("--w-asap", type=float, default=1.0)
    # 変更: マップを作る画像の大きさ（--map-scale）。poisson_asap_image.py のデバッグ用と同じ引数
    add_map_args(parser)
    # 変更: 手順5 の解き方（--solver asap / weighted）と weighted 用の引数
    add_solver_args(parser)
    # 正解ボックスの作り方（--bbox-mode, --bbox-n-per-side）。正解を作る側なので既定値を持たせる
    add_box_args(parser, from_settings=False)
    parser.add_argument("--save-mesh", action="store_true", help="評価用にノード位置を保存（val 用）")
    parser.add_argument("--workers", type=int, default=1,
                        help="並列プロセス数。1プロセスあたり分解に約4〜8GBのメモリを使う"
                             "（--solver weighted なら約1GB。変更: 追記）")
    parser.add_argument("--limit", type=int, default=None, help="試しに先頭の何枚だけ処理する")
    return parser.parse_args()


def main():
    args = parse_args()
    # 変更: マップの作り方の引数を先に確かめる（保存先を作る前に止める）
    validate_map_args(args.map_method, args.map_scale, args.cgp_genome)
    validate_solver_args(args)   # 変更: --solver asap に weighted 用の引数を付けていないか
    # 変更: ログを残すため、表示より先に保存先を作ってログを開始する
    os.makedirs(os.path.join(args.out_dir, "images"), exist_ok=True)
    if args.save_mesh:
        os.makedirs(os.path.join(args.out_dir, "meshes"), exist_ok=True)
    log_path = start_log(args.out_dir)

    print(f"正解ボックスの作り方: mode={args.bbox_mode}, n_per_side={args.bbox_n_per_side}")
    # 変更: マップの作り方と大きさ（cgp なら遺伝子JSONの場所・解像度・処理手順も）
    print(describe_map_method(args.map_method, args.map_scale, args.cgp_genome))
    if args.map_method == "cgp":
        # 変更: 使った遺伝子JSONを出力先にコピーする（元のファイルが後で上書きされても条件を追えるように）
        shutil.copyfile(args.cgp_genome, os.path.join(args.out_dir, CGP_GENOME_COPY))
        print(f"遺伝子JSONのコピー: {os.path.join(args.out_dir, CGP_GENOME_COPY)}")
    print(f"拡大率: 全画像 {args.scale_expand}（固定）")
    # 変更: 手順5 の解き方（weighted なら実際に使う重み・制約の値もすべて出す）
    solver_kw = solver_kwargs(args)
    print(describe_solver(solver_kw, args.w_target, args.w_asap))

    with open(args.ann) as f:
        coco = json.load(f)
    anns_by_img = defaultdict(list)                # 画像 id -> その画像の正解
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    images = coco["images"][:args.limit] if args.limit else coco["images"]
    # 同じ大きさの画像を続けて処理すると、行列の分解の作り直しが減る
    images = sorted(images, key=lambda im: (im["height"], im["width"], im["id"]))
    jobs = [(im, anns_by_img[im["id"]]) for im in images]

    cfg = {"img_dir": args.img_dir, "out_dir": args.out_dir, "box": args.box,
           "thresh": args.thresh, "scale_expand": args.scale_expand,
           "scale_shrink": args.scale_shrink, "w_target": args.w_target,
           "w_asap": args.w_asap, "save_mesh": args.save_mesh,
           # 変更: 手順5 の解き方（solver, weighted_opts）
           "solver_kw": solver_kw,
           # 変更: マップを作る画像の大きさ
           "map_scale": args.map_scale,
           # 変更: マップの作り方（ワーカーの作業場所に関係なく読めるよう遺伝子JSONは絶対パスにする）
           "map_method": args.map_method,
           "cgp_genome": os.path.abspath(args.cgp_genome) if args.cgp_genome else None,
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
    # 変更: 復活。画像ごとの p と裏返りの箇所数（weighted なら制約の記録も）を CSV に残す
    csv_path = os.path.join(args.out_dir, PER_IMAGE_CSV)
    write_per_image_csv(csv_path, logs)

    print(f"完了: {len(new_images)} 枚, ボックス {len(new_anns)} 個")
    print(f"  裏返りのあった画像: {sum(lg['n_fold'] > 0 for lg in logs)} 枚")
    # 枚数だけでは差が見えにくいので、1枚あたりの裏返りの箇所数も出す
    print_fold_stats(np.array([lg["n_fold"] for lg in logs]))
    # 変更: 拡大領域の割合 p（エッジマップと CGP マップの比較用）
    print_expand_ratio_stats(np.array([lg["expand_ratio"] for lg in logs]))
    # 変更: weighted の制約の記録（満たせなかった画像の枚数・時間）
    print_solver_stats(logs)
    print(f"  変形後に幅か高さが1画素未満のボックス: {sum(lg['n_small'] for lg in logs)} 個"
          f"（mmdet の学習では読み込み時に除外される）")
    # 変更: 終了時刻と合計時間、ログの場所
    print(f"終了: {time.strftime('%Y-%m-%d %H:%M:%S')}（UTC）, 合計 {time.perf_counter() - t0:.0f}s")
    print(f"ログ: {log_path}")
    print(f"画像ごとの記録: {csv_path}")   # 変更: 復活した per_image.csv の場所


if __name__ == "__main__":
    main()