#!/usr/bin/env bash
# =============================================================================
# HERIDAL / ポアソン＋ASAP 2-05 / マップの比較用の変形データを作る実験変数ファイル
#
#   yolox_tiny_heridal_poisson_asap_2-05_cgp_s44.sh をもとにした。変更点:
#     - 条件の名前を環境変数 COND で受け取り、1つのファイルで全条件に使えるようにした
#       （条件ごとに違うのは、マップの作り方と、config・データの場所だけなので）
#     - 実行するのはデータ作成だけ。学習と評価は run_heridal_seeds.sh で行う
#
#   ふつうは make_heridal_map_data.sh から呼ばれる。1条件だけ作るとき（workspace で）:
#     COND=poisson_asap_2-05_cgp_s42 bash projects/Edge_poisson_asap/tools/scripts/run_pipeline.sh \
#         projects/Edge_poisson_asap/tools/scripts/exps/yolox_tiny_heridal_map_compare.sh
# =============================================================================

MODE="warp"
: "${COND:?環境変数 COND に条件の名前を入れてください（例: poisson_asap_2-05_cgp_s42）}"

# ---- 条件ごとのマップの作り方 -------------------------------------------------
FORCE_REGEN=0            # 0: 作成済みの split は飛ばす
case ${COND} in
  poisson_asap_2-05_map1)          # エッジ（内容サイズの画像からマップを作る）
    MAP_ARGS=(--map-scale 1)
    FORCE_REGEN=1 ;;               # 以前のデータが残っていても作り直す
  poisson_asap_2-05_cgp_isl2_s4[234])   # 新しい CGP
    CGP_GENOME="work_dirs/CGP/HERIDAL/HERIDAL_learned_a1.2_cw0_b1.5_isl2_t50_s${COND##*_s}/best_val_genome.json"
    MAP_ARGS=(--map-method cgp --cgp-genome "${CGP_GENOME}") ;;
  poisson_asap_2-05_cgp_s4[234])        # 以前の CGP
    CGP_GENOME="work_dirs/CGP/HERIDAL/HERIDAL_learned_a1.2_cw0_s${COND##*_s}/best_val_genome.json"
    MAP_ARGS=(--map-method cgp --cgp-genome "${CGP_GENOME}") ;;
  *) echo "エラー: 知らない条件です: ${COND}" >&2; exit 1 ;;
esac
if [[ -n "${CGP_GENOME:-}" && ! -f "${CGP_GENOME}" ]]; then
  echo "エラー: 遺伝子がありません: ${CGP_GENOME}" >&2; exit 1
fi

# ---- config と出力先 ----------------------------------------------------------
CONFIG="projects/Edge_poisson_asap/configs/yolox_tiny_heridal_${COND}.py"
DATA_WARP="data_ann/HERIDAL_${COND}"
# データ作成の記録（pipeline.log など）の置き場所。学習結果のフォルダとは分ける
TRAIN_DIR="work_dirs/yolox_tiny_heridal/map_data/${COND}"
EVAL_DIR="${TRAIN_DIR}"

# ---- 元データセットとアノテーション --------------------------------------------
IMG_DIR_TRAIN="data/HERIDAL/JPEGImages"
IMG_DIR_VAL="data/HERIDAL/JPEGImages"
IMG_DIR_TEST="data/HERIDAL/JPEGImages"
ANN_TRAIN="data_ann/HERIDAL/my_train.json"
ANN_VAL="data_ann/HERIDAL/my_val.json"
ANN_TEST="data_ann/HERIDAL/my_test.json"

# ---- データセット作成時の引数（マップ以外は全条件で同じ）-----------------------
# --w-target, --w-asap は付けない（既定値＝ASAP あり）
GEN_ARGS=(--scale-expand 2.0 --scale-shrink 0.5
          --bbox-mode mean --bbox-n-per-side 3
          "${MAP_ARGS[@]}")
GEN_WORKERS=${GEN_WORKERS:-2}   # 並列数。多いとメモリが足りなくなる（環境変数で変えられる）
MESH_SPLITS="val test"          # 逆写像を保存する split（評価で元の座標に戻すため）
MAX_FOLD_IMAGES=""              # 裏返りの枚数では止めない

# ---- 実行する段階：データ作成だけ ----------------------------------------------
STAGES="data"
PARALLEL_TEST_GEN=0

# 以下は学習・評価用の変数（今回は使わないが、run_pipeline.sh が参照するので置いておく）
EPOCH=50
CKPT="${TRAIN_DIR}/epoch_${EPOCH}.pth"
EVAL_SPLIT="test"
SCORE_THR=0.01
TRAIN_CFG_OPTS=()
TEST_CFG_OPTS=()