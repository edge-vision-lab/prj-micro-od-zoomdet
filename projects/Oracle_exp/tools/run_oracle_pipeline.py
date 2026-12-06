"""
tools/run_oracle_pipeline.py

オラクル実験の「データセットの生成 → 学習 → テスト → 評価」を、コマンド 1 つで進めるツール。
生成と学習は並行して進める（生成が終わった倍率から順に学習する）。

流れ:
  [生成（裏で進める）] 倍率ごとに train → val の順で make_oracle_dataset.py を呼ぶ（val は --save-mesh 付き）。
      すでに作り終えた split は飛ばす（make_oracle.log に「完了:」があれば作り終えたとみなす）。
      val が --save-mesh なしで作られていてメッシュがなければ、make_oracle_meshes.py でメッシュを足す。
  [学習・テスト（表で進める）] 倍率ごとに、その倍率の train と val（とメッシュ）ができるのを待ち、
      設定ファイルのひな形の __RATIO__ を倍率に置き換えた設定で mmdet の tools/train.py → tools/test.py を行う。
      tools/train.py には --train-args（既定 "--auto-scale-lr"）を付ける。学習率の基準は 64 枚なので、
      1GPU × 8 枚では学習率が 1/8 になる（一様縮小・ポアソン＋ASAP の学習と同じ条件）。
      テスト結果（results.bbox.json）がある倍率は、学習とテストを飛ばす。
      途中まで学習した倍率は --resume で続きから学習する。GPU は 1 枚なので、学習は 1 つずつ。
  [評価] 全倍率のテストが終わったら（--skip-eval のときは行わない）、eval_orig_coords.py（元の座標）と eval_warped_coords.py
      （変形後の座標）で全倍率を評価し、表を作る。

設定ファイルのひな形:
  一様縮小の設定ファイルをコピーし、データの場所のうち面積比の部分を __RATIO__ にしたもの
  （mmdet の作業場所 --mmdet-dir からの相対パスで書く）。
    train の ann_file = 'data_ann/VisDrone_oracle_shift_a__RATIO__/train/annotations.json'
    train の画像      = 'data_ann/VisDrone_oracle_shift_a__RATIO__/train/images/'
    val / test の ann_file と val_evaluator / test_evaluator の ann_file
                      = 'data_ann/VisDrone_oracle_shift_a__RATIO__/val/annotations.json'
    val / test の画像 = 'data_ann/VisDrone_oracle_shift_a__RATIO__/val/images/'
  倍率ごとの設定ファイルは、ひな形と同じフォルダに、名前の TEMPLATE を a1.25 などにして作る。

実行場所: workspace（いちばん上）。PYTHONPATH の設定は不要
  （設定ファイルが custom_imports で自作のモジュールを読む場合だけ、その場所を PYTHONPATH に加えること）
使い方（SSH が切れても止まらないよう tmux の中で）:
  python projects/Oracle_exp/tools/run_oracle_pipeline.py \\
      --area-ratios 1 1.25 1.5 1.75 2 \\
      --prefix VisDrone_oracle_shift --data-root data_ann \\
      --train-ann data_ann/VisDrone/my_train_crowd.json --train-img-dir data/VisDrone/VisDrone2019-DET-train/images \\
      --val-ann data_ann/VisDrone/my_val_crowd.json --val-img-dir data/VisDrone/VisDrone2019-DET-val/images \\
      --orig-val-ann data_ann/VisDrone/my_val.json \\
      --template projects/Oracle_exp/configs/yolox_tiny_visdrone_oracle_shift_TEMPLATE.py \\
      --work-root work_dirs/oracle_shift_autolr --skip-eval
出力:
  {work-root}/run_oracle_pipeline.log            このツールのログ
  {work-root}/train_args.json                    この出力先で使った学習のオプション。違うオプションで
                                                 同じ出力先を使おうとすると止める（結果が混ざらないように）
  {work-root}/gen_{split}_a{倍率}.log            生成の標準出力
  {work-root}/a{倍率}/                           学習の出力（重み・ログ）、train_stdout.log, test_stdout.log
  {work-root}/a{倍率}/results.bbox.json          変形後の画像での検出結果
  {work-root}/eval_orig_coords_summary.md        元の座標での評価の表（eval_orig_coords.py）
  {work-root}/eval_warped_coords_summary.md      変形後の座標での評価の表（eval_warped_coords.py）

前回からの変更点:
  - tools/train.py に --train-args（既定 "--auto-scale-lr"）を付けるようにした。
    11/28 より前のオラクル実験（work_dirs/oracle_shift）は付けずに学習していた（学習率が 8 倍）
  - 出力先ごとに学習のオプションを train_args.json に残し、違うオプションの結果が混ざらないようにした
    （記録のない古い出力先にテスト結果があるときも止める）
  - --skip-eval を追加（学習・テストまでで終わり、評価は別のコマンドで行う）

前々回からの変更点: run_oracle_experiments.py を作り直した（生成も中で行い、評価は 2 つの評価コードを呼ぶ）
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(TOOLS_DIR))
from oracle.coco_eval import setup_logger   # noqa: E402

TOKEN = "__RATIO__"
SPLITS = ("train", "val")


# ---------------------------------------------------------------------------
# 共通
# ---------------------------------------------------------------------------
def run(cmd, cwd, out_log, logger):
    """コマンドを実行し、標準出力と標準エラーを out_log に足していく。失敗したら例外を出す。"""
    logger.info(f"実行: {' '.join(cmd)}  (cwd={cwd}, 出力={out_log})")
    with open(out_log, "a", encoding="utf-8") as f:
        ret = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT).returncode
    if ret != 0:
        raise RuntimeError(f"失敗しました（終了コード {ret}）。{out_log} を確認してください")


def split_dir(args, ratio, split):
    """生成したデータセットの split のフォルダ（例: data_ann/VisDrone_oracle_shift_a1.25/train）。"""
    return os.path.join(args.data_root, f"{args.prefix}_a{ratio:.2f}", split)


def is_generated(path):
    """make_oracle_dataset.py がその split を作り終えたか（make_oracle.log に「完了:」があるか）。"""
    log = os.path.join(path, "make_oracle.log")
    if not os.path.exists(log):
        return False
    with open(log, encoding="utf-8") as f:
        return any("完了:" in line for line in f)


def has_meshes(val_dir):
    """val にメッシュがそろっているか（--save-mesh で作った、または make_oracle_meshes.py が終わった）。"""
    settings = os.path.join(val_dir, "settings.json")
    if os.path.exists(settings):
        with open(settings) as f:
            if json.load(f).get("save_mesh"):
                return True
    return os.path.exists(os.path.join(val_dir, "meshes", "mesh_check.json"))


def is_ready(args, ratio):
    """その倍率の train・val・val のメッシュがそろったか。"""
    return (all(is_generated(split_dir(args, ratio, s)) for s in SPLITS)
            and has_meshes(split_dir(args, ratio, "val")))


# ---------------------------------------------------------------------------
# 生成（別のスレッドで進める）
# ---------------------------------------------------------------------------
def generation_command(args, ratio, split):
    """make_oracle_dataset.py で 1 つの倍率・1 つの split を作るコマンド。"""
    ann, img_dir = (args.train_ann, args.train_img_dir) if split == "train" else (args.val_ann, args.val_img_dir)
    cmd = [sys.executable, os.path.join(TOOLS_DIR, "make_oracle_dataset.py"),
           "--ann", ann, "--img-dir", img_dir, "--out-root", args.data_root, "--prefix", args.prefix,
           "--split", split, "--area-ratios", str(ratio), "--workers", str(args.gen_workers),
           "--drop-ignored-in-output"] + shlex.split(args.gen_extra)
    if split == "val":
        cmd.append("--save-mesh")
    return cmd


def generate_all(args, logger, state):
    """全倍率のデータセットをそろえる（作り終えたものは飛ばす）。失敗したら state["error"] に入れて終わる。"""
    try:
        for ratio in args.area_ratios:
            for split in SPLITS:
                path = split_dir(args, ratio, split)
                if is_generated(path):
                    continue
                if args.skip_generation:
                    raise FileNotFoundError(f"データセットがありません（--skip-generation）: {path}")
                run(generation_command(args, ratio, split), os.getcwd(),
                    os.path.join(args.work_root, f"gen_{split}_a{ratio:.2f}.log"), logger)
            val_dir = split_dir(args, ratio, "val")
            if not has_meshes(val_dir):        # --save-mesh なしで作った古いデータセットにメッシュを足す
                run([sys.executable, os.path.join(TOOLS_DIR, "make_oracle_meshes.py"), "--split-dir", val_dir,
                     "--workers", str(args.gen_workers), "--settings-base", args.settings_base],
                    os.getcwd(), os.path.join(args.work_root, f"gen_meshes_a{ratio:.2f}.log"), logger)
            logger.info(f"a{ratio:.2f}: データセットがそろいました")
    except Exception as e:   # 学習側が待ち続けないよう、失敗を知らせる
        state["error"] = e
        logger.error(f"生成に失敗しました: {e}")


# ---------------------------------------------------------------------------
# 学習・テスト
# ---------------------------------------------------------------------------
def make_config(args, ratio):
    """ひな形の __RATIO__ を倍率に置き換えた設定ファイルをひな形と同じフォルダに作り、そのパスを返す。"""
    with open(args.template, encoding="utf-8") as f:
        text = f.read()
    stem = os.path.splitext(os.path.basename(args.template))[0]
    tag = f"a{ratio:.2f}"
    stem = stem.replace("TEMPLATE", tag) if "TEMPLATE" in stem else f"{stem}_{tag}"
    path = os.path.join(os.path.dirname(os.path.abspath(args.template)), stem + ".py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.replace(TOKEN, f"{ratio:.2f}"))
    return path


def wait_until_ready(args, ratio, logger, state):
    """その倍率のデータセットがそろうまで待つ（生成が失敗したら例外を出す）。"""
    first = True
    while not is_ready(args, ratio):
        if state.get("error"):
            raise RuntimeError(f"生成が失敗したので止めます: {state['error']}")
        if first:
            logger.info(f"a{ratio:.2f}: データセットの生成を待っています")
            first = False
        time.sleep(args.poll_sec)


def train_and_test(args, ratio, logger):
    """1 つの倍率を学習してテストし、変形後の画像での検出結果を results.bbox.json に保存する。"""
    work_dir = os.path.abspath(os.path.join(args.work_root, f"a{ratio:.2f}"))
    os.makedirs(work_dir, exist_ok=True)
    prefix = os.path.join(work_dir, "results")
    if os.path.exists(prefix + ".bbox.json"):
        logger.info(f"a{ratio:.2f}: テスト結果があるので、学習とテストを飛ばします")
        return
    cfg, mmdet = make_config(args, ratio), os.path.abspath(args.mmdet_dir)
    train_cmd = [sys.executable, "tools/train.py", cfg, "--work-dir", work_dir] + shlex.split(args.train_args)
    if os.path.exists(os.path.join(work_dir, "last_checkpoint")):
        train_cmd.append("--resume")           # 途中まで学習していれば続きから
    run(train_cmd, mmdet, os.path.join(work_dir, "train_stdout.log"), logger)
    with open(os.path.join(work_dir, "last_checkpoint")) as f:
        ckpt = f.read().strip()                # mmengine が残す、最後の重みのパス
    run([sys.executable, "tools/test.py", cfg, ckpt, "--work-dir", os.path.join(work_dir, "test"),
         "--cfg-options", f"test_evaluator.outfile_prefix={prefix}"],
        mmdet, os.path.join(work_dir, "test_stdout.log"), logger)
    logger.info(f"a{ratio:.2f}: 学習とテストが終わりました")


def check_train_args(args, logger):
    """
    出力先で使う学習のオプションを train_args.json に残す。
    すでに別のオプションで使った出力先なら、結果が混ざらないよう止める。
    """
    path = os.path.join(args.work_root, "train_args.json")
    if os.path.exists(path):
        with open(path) as f:
            used = json.load(f)["train_args"]
        if used != args.train_args:
            raise ValueError(f"この出力先は別の学習のオプション（{used!r}）で使われています: {args.work_root}。"
                             f"--work-root を別の場所にしてください（今回: {args.train_args!r}）")
    else:
        # train_args.json がないのにテスト結果がある出力先（11/28 より前に作ったもの）は、
        # どのオプションで学習したか分からないので使わない
        old = [d for d in sorted(os.listdir(args.work_root))
               if os.path.exists(os.path.join(args.work_root, d, "results.bbox.json"))]
        if old:
            raise ValueError(f"この出力先には学習のオプションの記録がない結果があります（{old}）: {args.work_root}。"
                             "前の結果を残すため、--work-root を別の場所にしてください")
        with open(path, "w") as f:
            json.dump({"train_args": args.train_args}, f, ensure_ascii=False)
    logger.info(f"学習のオプション: {args.train_args!r}")


# ---------------------------------------------------------------------------
# 評価
# ---------------------------------------------------------------------------
def evaluate_all(args, logger):
    """全倍率を、元の座標と変形後の座標の両方で評価する。"""
    ratios = [str(r) for r in args.area_ratios]
    common = ["--work-root", args.work_root, "--data-root", args.data_root, "--prefix", args.prefix,
              "--area-ratios", *ratios]
    run([sys.executable, os.path.join(TOOLS_DIR, "eval_orig_coords.py"), *common,
         "--orig-ann", args.orig_val_ann, "--edge-dir", args.edge_dir,
         "--seam-px", *[str(s) for s in args.seam_px]],
        os.getcwd(), os.path.join(args.work_root, "eval_orig_coords_stdout.log"), logger)
    run([sys.executable, os.path.join(TOOLS_DIR, "eval_warped_coords.py"), *common],
        os.getcwd(), os.path.join(args.work_root, "eval_warped_coords_stdout.log"), logger)
    logger.info(f"評価が終わりました: {args.work_root}/eval_orig_coords_summary.md, "
                f"{args.work_root}/eval_warped_coords_summary.md")


def parse_args():
    """コマンドライン引数を読む。パスは workspace からの相対パス。"""
    p = argparse.ArgumentParser(description="オラクル実験の生成・学習・テスト・評価をまとめて進める")
    p.add_argument("--area-ratios", type=float, nargs="+", required=True, help="面積比（この順に学習する）")
    p.add_argument("--prefix", required=True, help="データセットのフォルダ名の先頭（例: VisDrone_oracle_shift）")
    p.add_argument("--data-root", required=True, help="データセットの親フォルダ（例: data_ann）")
    p.add_argument("--train-ann", required=True, help="train の元の正解（ignored を iscrowd で残した json）")
    p.add_argument("--train-img-dir", required=True, help="train の元画像のフォルダ")
    p.add_argument("--val-ann", required=True, help="val の元の正解（ignored を iscrowd で残した json）")
    p.add_argument("--val-img-dir", required=True, help="val の元画像のフォルダ")
    p.add_argument("--orig-val-ann", required=True, help="評価に使う元の座標の val の正解（ignored なし）")
    p.add_argument("--template", required=True, help=f"設定ファイルのひな形（面積比の部分を {TOKEN} にしたもの）")
    p.add_argument("--work-root", required=True, help="学習・テスト・評価の出力の場所")
    p.add_argument("--mmdet-dir", default=".", help="mmdet の作業場所（tools/train.py がある所。既定は workspace）")
    p.add_argument("--train-args", default="--auto-scale-lr",
                   help='tools/train.py に足す引数（既定 "--auto-scale-lr"。付けないときは ""）')
    p.add_argument("--skip-eval", action="store_true",
                   help="評価をしない（学習・テストまでで終わる。評価は eval_orig_coords.py と "
                        "eval_warped_coords.py を別に実行する）")
    p.add_argument("--gen-workers", type=int, default=12, help="生成の並列プロセス数")
    p.add_argument("--gen-extra", default="", help='make_oracle_dataset.py に足す引数（例: "--layout fixed"）')
    p.add_argument("--skip-generation", action="store_true", help="生成しない（そろっていないデータセットがあれば止める）")
    p.add_argument("--settings-base", default="projects/Oracle_exp",
                   help="古いデータセットにメッシュを足すときの、settings.json の相対パスの基準（make_oracle_meshes.py）")
    p.add_argument("--edge-dir", default=os.path.join(os.path.dirname(os.path.dirname(TOOLS_DIR)), "Edge_poisson_asap"),
                   help="Edge_poisson_asap の場所（元の座標の評価で使う）")
    p.add_argument("--seam-px", type=float, nargs="+", default=[0.0, 1.0],
                   help="元の座標の評価（mesh）での、物体の枠の外側の手直しの幅[px]")
    p.add_argument("--poll-sec", type=int, default=60, help="データセットの生成を確かめる間隔[秒]")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.work_root, exist_ok=True)
    logger = setup_logger(os.path.join(args.work_root, "run_oracle_pipeline.log"), "run_oracle_pipeline")
    logger.info(f"args={vars(args)}")
    with open(args.template, encoding="utf-8") as f:
        if TOKEN not in f.read():
            raise ValueError(f"ひな形に {TOKEN} がありません: {args.template}")
    check_train_args(args, logger)

    # 生成を別のスレッドで始め、そろった倍率から学習する
    state = {}
    gen = threading.Thread(target=generate_all, args=(args, logger, state), daemon=True)
    gen.start()
    for ratio in args.area_ratios:
        wait_until_ready(args, ratio, logger, state)
        train_and_test(args, ratio, logger)
    gen.join()
    if state.get("error"):
        raise RuntimeError(f"生成が失敗しました: {state['error']}")

    if args.skip_eval:
        logger.info("学習とテストが終わりました（--skip-eval なので評価はしていません）")
        return
    evaluate_all(args, logger)
    logger.info("すべて終わりました")


if __name__ == "__main__":
    main()