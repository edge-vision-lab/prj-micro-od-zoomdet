"""
Optuna によるポアソン＋ASAP変形のパラメータ探索の「設定」をまとめたファイル。

環境に合わせて書き換える場所（パス・コマンド・設定ファイル名など）は、すべてこのファイルに集めてある。
探索の本体は optuna_search.py、1試行分の処理（生成・学習・枝刈り・後片付け）は optuna_trial.py。
置き場所: projects/Edge_poisson_asap/tools/param_search/（3ファイルとも同じフォルダに置く）

パスや範囲を変えるときは、このファイルだけを書き換えればよい。
"""
from pathlib import Path

# ===========================================================================
# 作業場所
# ===========================================================================
# mmdet の作業場所。生成・学習のコマンドはすべてここをカレントディレクトリにして実行する
WORKSPACE = Path("/home/saito-rina/workspace")
# 自作コード（edge_poisson_asap）のあるプロジェクト。学習時に PYTHONPATH へ加える
PROJECT_DIR = WORKSPACE / "projects/Edge_poisson_asap"
# 試行ごとの学習結果（ログ・val の記録・best の重み）を置く場所
OPTUNA_ROOT = WORKSPACE / "work_dirs/optuna_poisson_asap"
# 試行ごとに生成する変形後データセットを置く場所（学習後に消す）
DATA_ROOT = WORKSPACE / "data_ann/optuna_poisson_asap"

# ===========================================================================
# Optuna の study（探索全体の記録）
# ===========================================================================
STUDY_NAME = "visdrone_poisson_asap_mean3"
# 探索の記録ファイル。2つのプロセスから同時に書き込んでも壊れない形式（JournalStorage）で保存する
STORAGE_PATH = OPTUNA_ROOT / "optuna_journal.log"
# GPU を使う学習を同時に1つだけにするためのロックファイル
GPU_LOCK_PATH = OPTUNA_ROOT / "gpu.lock"
# 探索全体の画面出力を残すログ（プロセスごとに分ける。{worker_id} はプロセスの番号）
SEARCH_LOG_TEMPLATE = "search_worker{worker_id}.log"
# --show で表示した結果一覧を残すログ（表示のたびに上書き）
RESULTS_LOG_PATH = OPTUNA_ROOT / "results.log"
# 画像生成も同時に1つだけにするためのロックファイル
# （2プロセスが同時に生成すると、行列の分解のメモリ（1ワーカーあたり約4〜8GB）が2倍になるため）
GEN_LOCK_PATH = OPTUNA_ROOT / "generate.lock"
# パラメータの選び方の乱数の種（再現性のため固定）
SEED = 0

# ===========================================================================
# 探索範囲
# ===========================================================================
# 拡大する辺の倍率。VisDrone で 3.0 より 2.0 が良かったので、下限を 2.0 より下まで広げた
SCALE_EXPAND_RANGE = (1.2, 5.0)
# 縮小する辺の倍率
SCALE_SHRINK_RANGE = (0.1, 0.9)
# 重みの比 w_asap / w_target（対数スケールで探索する）。
# 変形結果はこの比だけで決まる（A と b を w_target で割っても解が同じ）ので、w_target は 1 に固定する
ASAP_RATIO_RANGE = (0.05, 20.0)
W_TARGET = 1.0
# 最初に必ず試す値（現在の既定値）。Optuna でどれだけ良くなったかの基準にする
DEFAULT_PARAMS = {"scale_expand": 2.0, "scale_shrink": 0.5, "asap_ratio": 1.0}

# ===========================================================================
# スコア（全体 AP と小物体 AP を、一様縮小を基準にした相対値で同じ重みに平均する）
# ===========================================================================
# 一様縮小（YOLOX-tiny、800x800 枠、50 エポック）の2回分の平均
#   mAP  : 0.18871（11/09）と 0.18827（11/20）
#   mAP_s: 0.10960（11/09）と 0.10973（11/20）
AP_BASE = 0.1885
APS_BASE = 0.1097
# 学習中の val の記録（scalars.json）で使われているキー名
METRIC_AP_KEY = "coco/bbox_mAP"
METRIC_APS_KEY = "coco/bbox_mAP_s"

# ===========================================================================
# 枝刈り（見込みの低い試行を学習の途中で打ち切る）
# ===========================================================================
VAL_INTERVAL = 5            # 何エポックごとに val を測るか（途中経過を Optuna に知らせる間隔）
PRUNE_WARMUP_EPOCHS = 20    # このエポックまでは打ち切らない（学習初期は差が出にくいため）
PRUNE_STARTUP_TRIALS = 5    # 最初の5試行は打ち切らない（比べる相手を先に貯めるため）
POLL_SECONDS = 60           # 学習中に val の記録を見に行く間隔（秒）

# ===========================================================================
# 画像生成（tools/make_deformed_dataset.py を train と val の2回呼ぶ）
# ===========================================================================
# 生成スクリプト（make_deformed_dataset.py は自分で edge_poisson_asap を import の探索先に加えるので、
# 作業場所（WORKSPACE）から実行しても動く）
GEN_SCRIPT = "projects/Edge_poisson_asap/tools/make_deformed_dataset.py"
# 並列プロセス数。1プロセスあたり約4〜8GBのメモリを使う。
# 学習（データ読み込み num_workers=8 を含む）と同時に動くので、CPU 20コア・空きメモリ約55GBに対して控えめにした
GEN_WORKERS = 4
# 正解ボックスの作り方（mean3 = 四隅＋辺の中点の平均）
BBOX_ARGS = ["--bbox-mode", "mean", "--bbox-n-per-side", "3"]
# train と val それぞれの元データ。出力は {data_dir}/train と {data_dir}/val になる
#   save_mesh: 評価で元の座標に戻すためのノード位置・逆写像を保存するか（val だけでよい）
GEN_SPLITS = [
    {"name": "train",
     "ann": "data_ann/VisDrone/my_train.json",
     "img_dir": "data/VisDrone/VisDrone2019-DET-train/images",
     "save_mesh": False},
    {"name": "val",
     "ann": "data_ann/VisDrone/my_val.json",
     "img_dir": "data/VisDrone/VisDrone2019-DET-val/images",
     "save_mesh": True},
]

# ===========================================================================
# 学習コマンド
# ===========================================================================
# 学習に使う設定ファイル（mean3 の非一様縮小の設定を元にする）
TRAIN_CFG = "projects/Edge_poisson_asap/configs/yolox_tiny_visdrone_poisson_asap_mean3.py"
# 設定ファイルの一部を試行ごとに上書きする（--cfg-options に渡す）。{data_dir} は試行ごとに埋められる
# 生成されるデータの構成:
#   {data_dir}/train/images/*.png, {data_dir}/train/annotations.json
#   {data_dir}/val/images/*.png,   {data_dir}/val/annotations.json, {data_dir}/val/meshes/*.npz, {data_dir}/val/settings.json
# 上書きするのは、mean3 の設定ファイル（yolox_tiny_visdrone_poisson_asap_mean3.py）が差し替えている
# 3か所と同じ: 学習・検証の ann_file と data_prefix.img、評価クラスの mesh_dir。
# {data_dir} は絶対パスなので、ベースの設定に data_root があってもそれに足されずにそのまま使われる。
# test_dataloader / test_evaluator は学習中は使わないので上書きしない
# （設定ファイルの test_dataloader = val_dataloader は読み込み時に値がコピーされるだけで、ここでの上書きは伝わらない）
TRAIN_CFG_OPTIONS = [
    # 学習データ
    "train_dataloader.dataset.ann_file={data_dir}/train/annotations.json",
    "train_dataloader.dataset.data_prefix.img={data_dir}/train/images/",
    # 検証データ
    "val_dataloader.dataset.ann_file={data_dir}/val/annotations.json",
    "val_dataloader.dataset.data_prefix.img={data_dir}/val/images/",
    # 評価で検出結果を元の座標に戻すときのメッシュ
    "val_evaluator.mesh_dir={data_dir}/val/meshes",
    # 途中経過を Optuna に知らせるための val の間隔
    f"train_cfg.val_interval={VAL_INTERVAL}",
]