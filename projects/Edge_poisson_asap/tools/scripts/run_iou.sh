#!/usr/bin/env bash
# ===========================================================================
# 学習済みの条件を、IoU 0.0025 と 0.5 の AP で評価する（元座標・変形後座標。HERIDAL・SeaDronesSee 共用）
#
# 学習も推論もしない。run_seeds.sh（最後の引数が eval）が保存した検出結果を読み、
# tools/eval_iou_thr.py を条件とシードの数だけ呼んで、最後に表にまとめる（summarize_iou.py）。
#
# 使い方（workspace で。引数は run_seeds.sh と同じ）:
#   bash projects/Edge_poisson_asap/tools/scripts/run_iou.sh \
#       <データセット> <設定> "<条件 ...>" "<シード ...>"
#   例) bash .../run_iou.sh sds base "uniform poisson_asap_2-05_cgp_isl2_s42" "1 2 3"
#
# 読む検出結果（<評価先> = work_dirs/<config の頭>/eval_<条件>_<設定>_trainseed<シード>。base は設定の名前なし）:
#   一様縮小   : <評価先>/results.bbox.json
#   非一様縮小 : <評価先>/deformed_eval/pred_deformed.json（変形後座標）と pred_orig.json（元座標）
# 出力:
#   1回ごとのログ : <評価先>/iou_eval/eval_iou_thr.log
#   まとめ        : work_dirs/<config の頭>/seeds_summary/summary_iou_<設定>.log
#                   （引数で選んだ条件だけを載せる。実行するたびに上書きする）
# ===========================================================================
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo '使い方: bash run_iou.sh <heridal|sds> <base|b16e50など> "<条件 ...>" "<シード ...>"' >&2
  exit 1
fi
DATASET=$1
SETTING=$2
read -r -a CONDS <<< "$3"
read -r -a SEEDS <<< "$4"

# ---- データセットごとに違うもの（run_seeds.sh と同じ）-----------------------------
case $DATASET in
  heridal) CONFIG_HEAD=yolox_tiny_heridal; DATA_HEAD=HERIDAL;      EVAL_SPLIT=test ;;
  sds)     CONFIG_HEAD=yolox_tiny_sds;     DATA_HEAD=SeaDronesSee; EVAL_SPLIT=val ;;
  *) echo "エラー: データセットは heridal か sds にしてください: $DATASET" >&2; exit 1 ;;
esac

IOU_THRS=(0.0025 0.5)             # 0.5 は、学習時の評価（mAP_50）と一致するかの確認にも使う
PROJ=projects/Edge_poisson_asap
ROOT=work_dirs/$CONFIG_HEAD
GT=data_ann/$DATA_HEAD/my_${EVAL_SPLIT}.json   # 元画像の座標の正解
SUMMARY=$ROOT/seeds_summary/summary_iou_${SETTING}.log

# 設定の名前を、保存先の名前に付ける印にする（base だけ印なし。run_seeds.sh と同じ）
if [[ $SETTING == base ]]; then TAG=""; else TAG="_$SETTING"; fi
eval_dir_of() { echo "$ROOT/eval_$1${TAG}_trainseed$2"; }   # 引数: 条件 シード

# ---- 実行前の確認 ----------------------------------------------------------
if [[ ! -f tools/test.py || ! -f $PROJ/tools/eval_iou_thr.py ]]; then
  echo "エラー: workspace で実行してください（$PROJ/tools/eval_iou_thr.py も必要です）" >&2
  exit 1
fi
for c in "${CONDS[@]}"; do
  for s in "${SEEDS[@]}"; do
    d=$(eval_dir_of "$c" "$s")
    if [[ $c == uniform ]]; then files=("$d/results.bbox.json")
    else files=("$d/deformed_eval/pred_deformed.json" "$d/deformed_eval/pred_orig.json"); fi
    for f in "${files[@]}"; do
      [[ -f $f ]] || { echo "エラー: 検出結果がありません: $f" >&2; exit 1; }
    done
  done
done
export PYTHONPATH=$PROJ:${PYTHONPATH:-}

# ---- 1回分の評価 -------------------------------------------------------------
eval_one() {   # 引数: 条件 シード
  local d; d=$(eval_dir_of "$1" "$2")
  mkdir -p "$d/iou_eval"
  echo "[IoU評価] $1 シード$2"
  if [[ $1 == uniform ]]; then
    # 一様縮小は元座標だけで測る（縦横を一定の倍率で縮めても IoU は変わらないので、縮小後の座標でも同じ値になる）
    python "$PROJ/tools/eval_iou_thr.py" --gt "$GT" --pred "$d/results.bbox.json" \
      --iou-thrs "${IOU_THRS[@]}" > "$d/iou_eval/eval_iou_thr.log" 2>&1
  else
    python "$PROJ/tools/eval_iou_thr.py" --warp-dir "data_ann/${DATA_HEAD}_$1/$EVAL_SPLIT" --gt-orig "$GT" \
      --pred-deformed "$d/deformed_eval/pred_deformed.json" \
      --pred-orig "$d/deformed_eval/pred_orig.json" \
      --coord-space both --iou-thrs "${IOU_THRS[@]}" > "$d/iou_eval/eval_iou_thr.log" 2>&1
  fi || { echo "エラー: 評価に失敗しました。ログ: $d/iou_eval/eval_iou_thr.log" >&2; tail -n 5 "$d/iou_eval/eval_iou_thr.log" >&2; exit 1; }
}

for c in "${CONDS[@]}"; do
  for s in "${SEEDS[@]}"; do eval_one "$c" "$s"; done
done

mkdir -p "$(dirname "$SUMMARY")"
python "$PROJ/tools/scripts/summarize_iou.py" --root "$ROOT" --tag "$TAG" --gt "$GT" \
  --data-head "$DATA_HEAD" --split "$EVAL_SPLIT" \
  --conds "${CONDS[@]}" --seeds "${SEEDS[@]}" 2>&1 | tee "$SUMMARY"
echo "まとめ: $SUMMARY"