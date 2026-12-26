"""
非一様縮小＋検出の処理時間を、1枚ずつ（バッチ1）・段階ごとに分けて測る

段階: マップ作成 / 順写像（連立方程式を解く）/ 逆写像 / remap / 検出器の推論 / 枠の逆変換
     （比較用に、一様縮小の検出器の推論時間も測れる）
各段階の測り方は pipeline_timing.py を参照。

【LU 分解について】
  順写像は、画像（マップ）の大きさごとに最初の1回だけ行列の分解を行い、2回目からは使い回す。
  実際の運用では分解は済んでいる前提なので、既定では「初めて出てきた大きさの画像」だけ、
  測る前に1回、時間を測らずに変形しておく（予行）。こうすると、測った時間には分解が入らない。
  --no-prime を付けると予行をせず、分解を含んだ時間（初回の時間）を測れる。
  予行は「画像の大きさ」ごとに行い、画像ごとには行わない
  （分解の使い回しが大きさ単位であることを前提にしている。画像ごとに予行すると、
    もし分解がマップの中身にも依存していた場合に、本来かかる時間を隠してしまうため）。

【測らないもの】
  画像の読み込み（cv2.imread）、確認用画像の保存。
  GPU を他の学習と共有していると時間が伸びるので、学習を止めた状態で測ること。

置き場所: projects/Edge_poisson_asap/tools/benchmark_time/benchmark_pipeline.py
         （変更: tools/ から tools/benchmark_time/ へ移動。pipeline_timing.py も同じ場所に置く）
  tools/ にある deformed_predict.py（と、それが読み込む eval_common.py）を使うので、
  1つ上の tools/ を import の探索先に加えている（下の sys.path の行）。

実行（projects/Edge_poisson_asap/ で。edge_poisson_asap と cgp を読み込むため PYTHONPATH=. を付ける）:
    PYTHONPATH=. python tools/benchmark_time/benchmark_pipeline.py --image 画像かフォルダ --limit 20 \
        --map-method cgp --cgp-genome 遺伝子JSON \
        --config 提案手法の検出器の設定 --checkpoint 重み --warp-dir 変形後データセット \
        [--uniform-config 一様縮小の設定 --uniform-checkpoint 重み] \
        --out-dir ../../work_dirs/benchmark_pipeline/名前 2>&1 | tee 名前.log
"""
import argparse
import os
import sys

import cv2

# 変更: tools/benchmark_time/ に移したので、1つ上の tools/ を import の探索先に加える
#       （deformed_predict.py と、それが読み込む eval_common.py は tools/ にあるため）。
#       pipeline_timing.py はこのファイルと同じ場所なので、そのまま読み込める
TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from pipeline_timing import (build_array_pipeline, detect_xywh, median_row, summarize,
                             time_inverse_bbox, time_warp, timed, write_csv)

# 段階の並び（表と CSV の列の順番）
WARP_KEYS = ["map", "forward", "inverse_map", "remap"]
STAGE_KEYS = WARP_KEYS + ["warp_total", "detect", "inverse_bbox", "proposed_total", "uniform"]
INFO_KEYS = ["name", "width", "height", "primed", "p", "n_fold", "n_det"]


# ===========================================================================
# 引数
# ===========================================================================
def parse_args():
    """
    コマンドライン引数を読む。
    変形の強さ・マップ・解き方の引数は poisson_asap_image.py と同じ名前・同じ既定値にしてある
    （add_map_args, add_solver_args をそのまま使う）。
    """
    from edge_poisson_asap.poisson_asap_image import add_map_args, add_solver_args
    parser = argparse.ArgumentParser(description="非一様縮小＋検出の処理時間を段階ごとに測る")
    parser.add_argument("--image", nargs="+", required=True, help="元画像のファイルまたはフォルダ（複数可）")
    parser.add_argument("--limit", type=int, default=20, help="フォルダから取り出す枚数（既定 20）")
    parser.add_argument("--box", type=int, nargs=2, default=[800, 800], metavar=("W", "H"),
                        help="縮小の枠（幅 高さ）。既定 800 800")
    # --- 変形の強さ（poisson_asap_image.py と同じ引数・既定値）---
    parser.add_argument("--thresh", type=float, default=0.5, help="マップ縮小時の閾値")
    parser.add_argument("--scale-expand", type=float, default=2.0, help="拡大領域の目標倍率（既定 2.0）")
    parser.add_argument("--scale-shrink", type=float, default=0.5, help="縮小領域の目標倍率（既定 0.5）")
    parser.add_argument("--w-target", type=float, default=1.0, help="[asap] 目標倍率を優先する強さ")
    parser.add_argument("--w-asap", type=float, default=1.0, help="[asap] 形のゆがみを抑える強さ")
    parser.add_argument("--inverse-method", default="fast",
                        help="逆写像の作り方（nonuniform_resize の既定と同じ fast）")
    add_map_args(parser)       # --map-scale, --map-method, --cgp-genome
    add_solver_args(parser)    # --solver と weighted 用の引数
    # --- 検出器（指定しなければ変形の時間だけ測る）---
    parser.add_argument("--config", default=None, help="提案手法（非一様縮小）の検出器の設定ファイル")
    parser.add_argument("--checkpoint", default=None, help="提案手法の検出器の重み")
    parser.add_argument("--uniform-config", default=None, help="比較用: 一様縮小の検出器の設定ファイル")
    parser.add_argument("--uniform-checkpoint", default=None, help="比較用: 一様縮小の検出器の重み")
    parser.add_argument("--device", default="cuda:0")
    # --- 枠の逆変換の方式（--warp-dir の settings.json から決めるか、直接指定する）---
    parser.add_argument("--warp-dir", default=None,
                        help="変形後データセットの場所。settings.json から枠の逆変換の方式を読む")
    parser.add_argument("--bbox-mode", default=None, help="枠の逆変換の方式（settings.json の bbox_mode と同じ値）")
    parser.add_argument("--n-per-side", type=int, default=None, help="枠の辺あたりの点の数（mean3 なら 3）")
    # --- 測り方 ---
    parser.add_argument("--repeat", type=int, default=1,
                        help="1枚を何回測るか（2以上なら中央値を使う。既定 1）")
    parser.add_argument("--no-prime", action="store_true",
                        help="予行をしない（初めての大きさの画像で、LU 分解を含めた時間になる）")
    parser.add_argument("--detector-warmup", type=int, default=5,
                        help="測る前に検出器を空回しする回数（GPU の準備を時間に含めないため。既定 5）")
    parser.add_argument("--out-dir", default="../../work_dirs/benchmark_pipeline",
                        help="結果（timing_per_image.csv, summary.txt）の保存先")
    return parser.parse_args()


def check_args(args):
    """引数の組み合わせを確かめる（指定したつもりで使われないのを防ぐ）"""
    from edge_poisson_asap.poisson_asap_image import validate_map_args, validate_solver_args
    validate_map_args(args.map_method, args.map_scale, args.cgp_genome)
    validate_solver_args(args)
    if (args.config is None) != (args.checkpoint is None):
        raise ValueError("--config と --checkpoint は両方指定してください")
    if (args.uniform_config is None) != (args.uniform_checkpoint is None):
        raise ValueError("--uniform-config と --uniform-checkpoint は両方指定してください")
    if args.config and args.warp_dir is None and (args.bbox_mode is None or args.n_per_side is None):
        raise ValueError("枠の逆変換の方式が必要です: --warp-dir か、--bbox-mode と --n-per-side を指定してください")


def resolve_box_method(args):
    """
    枠の逆変換の方式 (bbox_mode, n_per_side) を決める。
    --warp-dir があれば deformed_predict.print_settings（settings.json を表示して方式を決める）を使う。
    """
    if args.warp_dir is not None:
        from deformed_predict import print_settings
        return print_settings(args.warp_dir, args.bbox_mode, args.n_per_side)
    return args.bbox_mode, args.n_per_side


# ===========================================================================
# 1枚分の計測
# ===========================================================================
def measure_once(img, args, map_kw, warp_kw, det, uni, box_method):
    """
    1枚を1回測る。
    det, uni: (検出器, パイプライン) または None（指定しなかった検出器は測らない）
    Returns: 段階ごとの時間（秒）の dict と、記録用の情報（p, 裏返り, 検出数）
    """
    times, outputs = time_warp(img, tuple(args.box), map_kw, warp_kw)
    times["warp_total"] = sum(times[k] for k in WARP_KEYS)
    info = {"p": f"{outputs['p']:.3f}", "n_fold": outputs["n_fold"], "n_det": ""}
    if det is not None:
        # 変形後の画像で推論（変形後の座標で出る）-> 逆写像で元の座標へ戻す
        boxes, times["detect"] = timed(detect_xywh, det[0], outputs["warped"], det[1])
        _, times["inverse_bbox"] = time_inverse_bbox(boxes, outputs["maps"], box_method)
        times["proposed_total"] = times["warp_total"] + times["detect"] + times["inverse_bbox"]
        info["n_det"] = len(boxes)
    if uni is not None:
        # 一様縮小: 元画像をそのまま渡す（mmdet の Resize で縮小され、元の座標で返る）
        _, times["uniform"] = timed(detect_xywh, uni[0], img, uni[1])
    return times, info


def load_detector(config, checkpoint, device):
    """検出器と、配列用の test パイプラインを用意する"""
    from mmdet.apis import init_detector
    model = init_detector(config, checkpoint, device=device)
    return model, build_array_pipeline(model)


def warmup_detectors(img, args, map_kw, warp_kw, det, uni):
    """
    GPU の準備（初回の CUDA の初期化など）を時間に含めないよう、測る前に検出器を空回しする。
    提案手法の検出器には変形後の画像を、一様縮小の検出器には元画像を渡す（本番と同じ入力の大きさ）。
    """
    if det is None and uni is None:
        return
    _, outputs = time_warp(img, tuple(args.box), map_kw, warp_kw)
    for _ in range(args.detector_warmup):
        if det is not None:
            detect_xywh(det[0], outputs["warped"], det[1])
        if uni is not None:
            detect_xywh(uni[0], img, uni[1])


# ===========================================================================
# 本体
# ===========================================================================
def main():
    from edge_poisson_asap.poisson_asap_image import (collect_images, describe_map_method,
                                                      describe_solver, solver_kwargs)
    args = parse_args()
    check_args(args)
    os.makedirs(args.out_dir, exist_ok=True)

    # 変形の設定（nonuniform_resize に渡すものと同じ中身）
    map_kw = {"map_scale": args.map_scale, "map_method": args.map_method, "cgp_genome": args.cgp_genome}
    solver_kw = solver_kwargs(args)
    warp_kw = dict(thresh=args.thresh, scale_expand=args.scale_expand, scale_shrink=args.scale_shrink,
                   w_target=args.w_target, w_asap=args.w_asap, inverse_method=args.inverse_method,
                   **solver_kw)
    # どの設定で測ったかを最初に出す（ログに残すため）
    print(f"変形の設定: box={tuple(args.box)}, thresh={args.thresh}, scale_expand={args.scale_expand}, "
          f"scale_shrink={args.scale_shrink}, inverse_method={args.inverse_method}")
    print(describe_map_method(args.map_method, args.map_scale, args.cgp_genome))
    print(describe_solver(solver_kw, args.w_target, args.w_asap))
    print(f"測り方: バッチ1, repeat={args.repeat}, 予行={'なし（分解を含む）' if args.no_prime else 'あり（分解を含まない）'}, "
          f"検出器の空回し={args.detector_warmup} 回")

    # 検出器の用意（指定されたものだけ）
    det = load_detector(args.config, args.checkpoint, args.device) if args.config else None
    uni = load_detector(args.uniform_config, args.uniform_checkpoint, args.device) if args.uniform_config else None
    box_method = resolve_box_method(args) if det is not None else None
    if det is not None or uni is not None:
        import torch
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    files = collect_images(args.image, args.limit)
    if not files:
        raise FileNotFoundError(f"画像が見つかりません: {args.image}")

    rows, seen_sizes, warmed = [], set(), False
    for path in files:
        img = cv2.imread(path)            # 読み込みの時間は測らない
        if img is None:
            print(f"[スキップ] 画像を読めません: {path}")
            continue
        name = os.path.splitext(os.path.basename(path))[0]
        # 予行: 初めて出てきた大きさなら、測る前に1回変形して LU 分解を済ませる（時間は捨てる）
        size_key = img.shape[:2]
        primed = (not args.no_prime) and size_key not in seen_sizes
        if primed:
            time_warp(img, tuple(args.box), map_kw, warp_kw)
        seen_sizes.add(size_key)
        # 検出器の空回しは最初の1枚で1回だけ
        if not warmed:
            warmup_detectors(img, args, map_kw, warp_kw, det, uni)
            warmed = True

        # 本番: repeat 回測って段階ごとの中央値を取る
        reps, info = [], None
        for _ in range(args.repeat):
            times, info = measure_once(img, args, map_kw, warp_kw, det, uni, box_method)
            reps.append(times)
        row = median_row(reps, STAGE_KEYS)
        row.update(info, name=name, width=img.shape[1], height=img.shape[0], primed=primed)
        rows.append(row)

        # 1枚ごとの結果（ミリ秒）
        parts = [f"{k} {row[k] * 1000:.1f}" for k in STAGE_KEYS if k in row]
        print(f"[{name}] {img.shape[1]}x{img.shape[0]}, p={info['p']}, 裏返り={info['n_fold']}, "
              f"予行={'あり' if primed else '-'} | " + ", ".join(parts) + " [ms]")

    # まとめ（平均・中央値・最小・最大）
    table = summarize(rows, STAGE_KEYS)
    print(f"\n=== {len(rows)} 枚のまとめ（1枚あたり） ===\n{table}")
    write_csv(os.path.join(args.out_dir, "timing_per_image.csv"), rows, STAGE_KEYS, INFO_KEYS)
    with open(os.path.join(args.out_dir, "summary.txt"), "w") as f:
        f.write(table + "\n")
    print(f"保存先: {args.out_dir}（timing_per_image.csv, summary.txt）")


if __name__ == "__main__":
    main()