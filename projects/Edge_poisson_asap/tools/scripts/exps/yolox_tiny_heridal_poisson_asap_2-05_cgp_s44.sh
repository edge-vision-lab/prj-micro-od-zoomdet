#!/usr/bin/env bash
# =============================================================================
# HERIDAL / ポアソン＋ASAP 2-05 / マップは CGP のシード44の遺伝子（exp_template.sh をコピーしたもの）
#
#   poisson_asap_2-05_cgp1 と比べる実験。変えたのは CGP の遺伝子だけ
#
#   実験ごとにこのファイルをコピーして値を書き換え、run_pipeline.sh に渡す。
#     例) cp tools/scripts/exp_template.sh tools/scripts/exps/yolox_tiny_heridal_poisson_asap_2-05_cgp_s44.sh
#         bash tools/scripts/run_pipeline.sh tools/scripts/exps/yolox_tiny_heridal_poisson_asap_2-05_cgp_s44.sh
#   ※ 長時間かかるので tmux の中で実行する想定
#   ※ このファイルは run_pipeline.sh から source（読み込み）されるだけで、単体では動かさない
#   ※ パスはすべて workspace/ からの相対パス（run_pipeline.sh は workspace/ に移動してから動く）
#
# =============================================================================

# ---- 実験の種類 -------------------------------------------------------------
# uniform : 一様縮小（データ作成と変形後座標での評価を飛ばす）
# warp    : 非一様縮小（DATA_WARP にデータセットを作ってから学習）
MODE="warp"

# ---- 学習・評価で使う設定ファイル（事前に自分で作成）-----------------------
CONFIG="projects/Edge_poisson_asap/configs/yolox_tiny_heridal_poisson_asap_2-05_cgp_s44.py"

# ---- 結果の置き場所 ---------------------------------------------------------
TRAIN_DIR="work_dirs/yolox_tiny_heridal/poisson_asap_2-05_cgp_s44"        # 学習の結果と train.log
EVAL_DIR="work_dirs/yolox_tiny_heridal/eval_poisson_asap_2-05_cgp_s44"    # 評価の結果と eval.log

# ---- 評価に使うチェックポイント ---------------------------------------------
EPOCH=50
CKPT="${TRAIN_DIR}/epoch_${EPOCH}.pth"

# ---- 元データセット（split ごとに個別指定）----------------------------------
# 作らない split は空文字 "" にする（SeaDronesSee・VisDrone は test の正解がないので空）
IMG_DIR_TRAIN="data/HERIDAL/JPEGImages"
IMG_DIR_VAL="data/HERIDAL/JPEGImages"
IMG_DIR_TEST="data/HERIDAL/JPEGImages"

# ---- 事前に作成した元座標のアノテーション（COCO 形式）----------------------
ANN_TRAIN="data_ann/HERIDAL/my_train.json"
ANN_VAL="data_ann/HERIDAL/my_val.json"
ANN_TEST="data_ann/HERIDAL/my_test.json"

# ---- 非一様縮小したデータセットの出力先（MODE=warp のときのみ使用）---------
# この下に train/ val/ test/ が作られる。CONFIG がここを指しているかを実行前に grep で確認する
DATA_WARP="data_ann/HERIDAL_poisson_asap_2-05_cgp_s44"

# ---- データセット作成時の引数（全 split 共通。--ann/--img-dir/--out-dir/--save-mesh は自動）
# 変更: --w-target, --w-asap は付けない（poisson_asap_2-05_cgp1 と同じ既定値＝ASAP あり にするため）
GEN_ARGS=(--scale-expand 2.0 --scale-shrink 0.5
          --bbox-mode mean --bbox-n-per-side 3
          --map-method cgp
          --cgp-genome work_dirs/CGP/heridal_num_images/n30_s44/best_val_genome.json)
# 並列プロセス数（1プロセスあたり約4〜8GBのメモリを使う）
GEN_WORKERS=2
# 逆写像（--save-mesh）を保存する split。評価で元の座標に戻す split だけでよい
MESH_SPLITS="val test"
# 裏返りのあった画像がこの枚数を超えたら学習の前で止める（空なら止めない）
MAX_FOLD_IMAGES=""

# ---- 評価 -------------------------------------------------------------------
# 最終評価に使う split（config の test_dataloader と合わせる。SDS・VisDrone は val、HERIDAL は test）
EVAL_SPLIT="test"
SCORE_THR=0.01
# 学習・評価の追加の --cfg-options（任意）
TRAIN_CFG_OPTS=()
TEST_CFG_OPTS=()

# ---- どの段階を実行するか（空白区切り。途中からやり直すときに使う）----------
#   data     : データセット作成（MODE=warp のみ）
#   train    : 学習
#   eval     : tools/test.py での評価（元の座標）
#   deformed : eval_deformed_orig_sizes.py での評価（変形後の座標。MODE=warp のみ）
STAGES="data train eval deformed"

# 1 にすると、学習中に test のデータセット作成を裏で並行して進める（メモリに余裕がある前提）
PARALLEL_TEST_GEN=1

# 1 にすると、既にできている split のデータセットも作り直す（0 なら既存はスキップ）
FORCE_REGEN=0