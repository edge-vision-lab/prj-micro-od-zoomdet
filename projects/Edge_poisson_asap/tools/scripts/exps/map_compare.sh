#!/usr/bin/env bash
# =============================================================================
# ポアソン＋ASAP 2-05 / マップの比較用の変形データを作る実験変数ファイル（HERIDAL・SeaDronesSee 共用）
#
#   データセットと条件の名前を、環境変数 DATASET と COND で受け取る。
#   条件ごとに違うのは、マップの作り方と、config・データの場所だけ。
#   実行するのはデータ作成だけ。学習と評価は run_seeds.sh で行う。
#   ふつうは make_map_data.sh から呼ばれる（run_pipeline.sh がこのファイルを読み込む）
# =============================================================================

MODE="warp"
: "${DATASET:?環境変数 DATASET に heridal か sds を入れてください}"
: "${COND:?環境変数 COND に条件の名前を入れてください（例: poisson_asap_2-05_cgp_s42）}"

# ---- データセットごとに違うもの ------------------------------------------------
case ${DATASET} in
  heridal)
    CONFIG_HEAD=yolox_tiny_heridal; DATA_HEAD=HERIDAL
    IMG_DIR_TRAIN="data/HERIDAL/JPEGImages"
    IMG_DIR_VAL="data/HERIDAL/JPEGImages"
    IMG_DIR_TEST="data/HERIDAL/JPEGImages"
    ANN_TEST="data_ann/HERIDAL/my_test.json"
    MESH_SPLITS="val test"          # 逆写像を保存する split（評価で元の座標に戻すため）
    EVAL_SPLIT="test" ;;
  sds)
    CONFIG_HEAD=yolox_tiny_sds; DATA_HEAD=SeaDronesSee
    IMG_DIR_TRAIN="data/SeaDronesSee/images/train"
    IMG_DIR_VAL="data/SeaDronesSee/images/val"
    IMG_DIR_TEST=""                 # test は正解が非公開なので作らない
    ANN_TEST=""
    MESH_SPLITS="val"
    EVAL_SPLIT="val" ;;
  *) echo "エラー: 知らないデータセットです: ${DATASET}" >&2; exit 1 ;;
esac
ANN_TRAIN="data_ann/${DATA_HEAD}/my_train.json"
ANN_VAL="data_ann/${DATA_HEAD}/my_val.json"

# ---- 条件ごとのマップの作り方 -------------------------------------------------
CGP_HEAD="work_dirs/CGP/${DATA_HEAD}/${DATA_HEAD}_learned_a1.2_cw0"   # 遺伝子のフォルダ名の頭
case ${COND} in
  poisson_asap_2-05_map1)          # エッジ（内容サイズの画像からマップを作る）
    MAP_ARGS=(--map-scale 1) ;;
  poisson_asap_2-05_cgp_isl2_s4[234])   # 新しい CGP
    CGP_GENOME="${CGP_HEAD}_b1.5_isl2_t50_s${COND##*_s}/best_val_genome.json"
    MAP_ARGS=(--map-method cgp --cgp-genome "${CGP_GENOME}") ;;
  poisson_asap_2-05_cgp_s4[234])        # 以前の CGP
    CGP_GENOME="${CGP_HEAD}_s${COND##*_s}/best_val_genome.json"
    MAP_ARGS=(--map-method cgp --cgp-genome "${CGP_GENOME}") ;;
  *) echo "エラー: 知らない条件です: ${COND}" >&2; exit 1 ;;
esac
if [[ -n "${CGP_GENOME:-}" && ! -f "${CGP_GENOME}" ]]; then
  echo "エラー: 遺伝子がありません: ${CGP_GENOME}" >&2; exit 1
fi

# ---- config と出力先 ----------------------------------------------------------
CONFIG="projects/Edge_poisson_asap/configs/${CONFIG_HEAD}_${COND}.py"
DATA_WARP="data_ann/${DATA_HEAD}_${COND}"
# データ作成の記録（pipeline.log など）の置き場所。学習結果のフォルダとは分ける
TRAIN_DIR="work_dirs/${CONFIG_HEAD}/map_data/${COND}"
EVAL_DIR="${TRAIN_DIR}"

# ---- データセット作成時の引数（マップ以外は全条件で同じ）-----------------------
# --w-target, --w-asap は付けない（既定値＝ASAP あり）
GEN_ARGS=(--scale-expand 2.0 --scale-shrink 0.5
          --bbox-mode mean --bbox-n-per-side 3
          "${MAP_ARGS[@]}")
GEN_WORKERS=${GEN_WORKERS:-2}   # 並列数。多いとメモリが足りなくなる（環境変数で変えられる）
FORCE_REGEN=${FORCE_REGEN:-0}   # 0: 作成済みの split は飛ばす、1: 作り直す（環境変数で変えられる）
MAX_FOLD_IMAGES=""              # 裏返りの枚数では止めない

# ---- 実行する段階：データ作成だけ ----------------------------------------------
STAGES="data"
PARALLEL_TEST_GEN=0

# 以下は学習・評価用の変数（今回は使わないが、run_pipeline.sh が参照するので置いておく）
EPOCH=50
CKPT="${TRAIN_DIR}/epoch_${EPOCH}.pth"
SCORE_THR=0.01
TRAIN_CFG_OPTS=()
TEST_CFG_OPTS=()