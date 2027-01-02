#!/usr/bin/env bash
# ===========================================================================
# 条件（一様縮小・2-05 など）× 学習シード で、検出器の学習と評価をまとめて行う（HERIDAL・SeaDronesSee 共用）
#
# 流れ: 学習 → 元座標の評価 → 変形後座標の評価 → まとめの表（summarize_seeds.py）
# データセットごとに違うもの（名前、最終評価に使う分割）は、下の case で決める
#
# 使い方（workspace で）:
#   bash projects/Edge_poisson_asap/tools/scripts/run_seeds.sh \
#       <データセット> <設定> "<条件 ...>" "<シード ...>" [eval|train]
#   例) bash .../run_seeds.sh sds b8e30 "uniform poisson_asap_2-05_cgp_isl2_s42" "1 2 3"
#       bash .../run_seeds.sh heridal b16e50 "uniform poisson_asap_2-05_map1" "1 2 3"
#
# 設定:
#   base         : config のまま（バッチ8・50エポック）
#   clip         : base に勾配クリッピングを足す
#   b16e50       : バッチ16・50エポック（数字は変えられる）
#   b16e50_clip  : 上に勾配クリッピングを足す
#
# 条件の名前: config の <config の頭>_<条件>.py と、変形データの data_ann/<データの頭>_<条件> に対応する
# 再実行    : 終わった学習・評価は飛ばす
# ===========================================================================
set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo '使い方: bash run_seeds.sh <heridal|sds> <base|clip|b16e50など> "<条件 ...>" "<シード ...>" [eval|train]' >&2
  exit 1
fi
DATASET=$1
SETTING=$2
read -r -a CONDS <<< "$3"
read -r -a SEEDS <<< "$4"
MODE=${5:-eval}
if [[ $MODE != eval && $MODE != train ]]; then
  echo "エラー: 5番目の引数は eval か train にしてください: $MODE" >&2
  exit 1
fi

# ---- データセットごとに違うもの ------------------------------------------------
case $DATASET in
  heridal) CONFIG_HEAD=yolox_tiny_heridal; DATA_HEAD=HERIDAL
           EVAL_SPLIT=test ;;            # 最終評価は test。学習中の確認は val
  sds)     CONFIG_HEAD=yolox_tiny_sds;     DATA_HEAD=SeaDronesSee
           EVAL_SPLIT=val ;;             # test の正解が非公開なので、val で最終評価する
  *) echo "エラー: データセットは heridal か sds にしてください: $DATASET" >&2; exit 1 ;;
esac

# ---- 設定 -----------------------------------------------------------------
SCORE_THR=0.01           # 評価に使う検出のスコアの下限（今までと同じ）
CLIP_NORM=35             # clip のときの勾配の大きさの上限（mmdet の他の config でよく使われる値）

PROJ=projects/Edge_poisson_asap
ROOT=work_dirs/$CONFIG_HEAD
SUMMARY_DIR=$ROOT/seeds_summary
SUMMARY=$SUMMARY_DIR/summary_${SETTING}.log
SUMMARIZER=$PROJ/tools/scripts/summarize_seeds.py   # まとめの表を作るコード

BATCH=8                  # config の値（b<バッチ>e<エポック> のときだけ下で変わる）
EPOCH=50                 # 学習するエポック数。評価もこのエポックで行う（val や test の値では選ばない）
TRAIN_OPTS=()            # 学習の設定ごとに足す引数（config の上書き）

# バッチとエポック数に合わせて config を上書きする引数を作る
set_schedule_opts() {
  WARMUP=$(( (EPOCH * 3 + 25) / 50 )) # ウォームアップの割合を config（50エポック中3）とそろえる（四捨五入。30なら2）
  if (( WARMUP < 1 )); then WARMUP=1; fi
  # ログを出す間隔。今までの「バッチ8で50回ごと」と同じ枚数ごとにする（1エポックの損失の点数をそろえるため）
  local log_interval=$(( 50 * 8 / BATCH ))
  if (( log_interval < 1 )); then log_interval=1; fi
  TRAIN_OPTS=(
    train_dataloader.batch_size="$BATCH"      # 学習率は auto_scale_lr がこの値に比例させる（16なら0.0025）
    train_cfg.max_epochs="$EPOCH"
    param_scheduler.0.end="$WARMUP"           # 0番目 = ウォームアップ
    param_scheduler.1.begin="$WARMUP"         # 1番目 = cos型で下げる部分。最後のエポックで最小になる
    param_scheduler.1.end="$EPOCH"
    param_scheduler.1.T_max="$(( EPOCH - WARMUP ))"
    default_hooks.logger.interval="$log_interval"
    log_processor.window_size="$log_interval" # ログの損失を平均する回数
  )
}

# 設定の名前を読み取る。TAG は保存先の名前に付ける印（base は印なし、clip は _clip）
if [[ $SETTING == base ]]; then
  TAG=""
elif [[ $SETTING == clip ]]; then
  TAG="_clip"
elif [[ $SETTING =~ ^b([1-9][0-9]*)e([1-9][0-9]*)(_clip)?$ ]]; then
  TAG="_$SETTING"
  BATCH=${BASH_REMATCH[1]}
  EPOCH=${BASH_REMATCH[2]}
  if (( EPOCH % 10 != 0 )); then      # val の評価が10エポックごとなので、最後のエポックの値が出るようにする
    echo "エラー: エポック数は10の倍数にしてください: $EPOCH" >&2; exit 1
  fi
  set_schedule_opts
else
  echo "エラー: 設定は base、clip、b16e50、b16e50_clip のような形にしてください: $SETTING" >&2
  exit 1
fi
if [[ $TAG == *_clip ]]; then
  # 足すと、学習ログに更新前の勾配の大きさ（grad_norm）も出る
  TRAIN_OPTS+=(optim_wrapper.clip_grad.max_norm="$CLIP_NORM" optim_wrapper.clip_grad.norm_type=2)
fi

# 名前の決め方を1か所にまとめる（引数: 条件 [シード]）
config_of()    { echo "$PROJ/configs/${CONFIG_HEAD}_$1.py"; }
data_of()      { echo "data_ann/${DATA_HEAD}_$1"; }
train_dir_of() { echo "$ROOT/$1${TAG}_trainseed$2"; }
eval_dir_of()  { echo "$ROOT/eval_$1${TAG}_trainseed$2"; }

# ---- 実行前の確認 ----------------------------------------------------------
if [[ ! -f tools/train.py || ! -d $PROJ ]]; then
  echo "エラー: workspace（tools/train.py がある場所）で実行してください" >&2
  exit 1
fi
[[ -f $SUMMARIZER ]] || { echo "エラー: まとめ用のコードがありません: $SUMMARIZER" >&2; exit 1; }
for c in "${CONDS[@]}"; do
  [[ -f $(config_of "$c") ]] || { echo "エラー: config がありません: $(config_of "$c")" >&2; exit 1; }
  [[ $c == uniform ]] && continue      # 一様縮小は変形データを使わない
  for s in $(printf '%s\n' train val "$EVAL_SPLIT" | sort -u); do
    [[ -f $(data_of "$c")/$s/annotations.json ]] || {
      echo "エラー: 変形データがありません: $(data_of "$c")/$s/annotations.json" >&2; exit 1; }
  done
  # 検出結果を元座標に戻すための逆写像があるか（ないと、学習の途中の val で止まる）
  for s in $(printf '%s\n' val "$EVAL_SPLIT" | sort -u); do
    [[ -d $(data_of "$c")/$s/meshes ]] || {
      echo "エラー: 逆写像がありません: $(data_of "$c")/$s/meshes" >&2; exit 1; }
  done
  # config が別の変形データを指していないか（取り違えの防止）
  grep -q "$(data_of "$c")/" "$(config_of "$c")" || {
    echo "エラー: $(config_of "$c") に $(data_of "$c")/ が書かれていません" >&2; exit 1; }
done

export PYTHONPATH=$PROJ:${PYTHONPATH:-}   # 評価クラス OriginalCoordsCocoMetric を読み込むため
export PYTHONUNBUFFERED=1                 # tee に通しても、ログがすぐ書き出されるようにする
mkdir -p "$SUMMARY_DIR"

# ---- 学習 ------------------------------------------------------------------
train_one() {   # 引数: 条件 シード
  local dir; dir=$(train_dir_of "$1" "$2")
  if [[ -f $dir/epoch_${EPOCH}.pth ]]; then
    echo "[学習] 完了済みなので飛ばす: $dir"
    return
  fi
  mkdir -p "$dir"
  local resume=()
  if [[ -f $dir/last_checkpoint ]]; then resume=(--resume); fi   # 途中で止まった場合だけ再開

  echo "[学習] $1 設定$SETTING（バッチ$BATCH・${EPOCH}エポック）シード$2 開始: $(date '+%F %T')"
  python tools/train.py "$(config_of "$1")" \
    --auto-scale-lr \
    --work-dir "$dir" \
    ${resume[@]+"${resume[@]}"} \
    --cfg-options randomness.seed="$2" ${TRAIN_OPTS[@]+"${TRAIN_OPTS[@]}"} \
    2>&1 | tee -a "$dir/train.log"
}

# ---- 元座標の評価（最終評価の分割）-----------------------------------------------------
eval_orig() {   # 引数: 条件 シード
  local out; out=$(eval_dir_of "$1" "$2")
  local log=$out/eval.log
  if [[ -f $log ]] && grep -q 'bbox_mAP_copypaste:' "$log"; then
    echo "[元座標の評価] 完了済みなので飛ばす: $out"
    return
  fi
  mkdir -p "$out"
  python tools/test.py "$(config_of "$1")" "$(train_dir_of "$1" "$2")/epoch_${EPOCH}.pth" \
    --work-dir "$out" \
    --cfg-options \
      test_evaluator.outfile_prefix="$out/results" \
      model.test_cfg.score_thr="$SCORE_THR" \
      test_dataloader.num_workers=0 test_dataloader.persistent_workers=False \
    2>&1 | tee "$log"
}

# ---- 変形後座標の評価（最終評価の分割）---------------------------------------------------
eval_deformed() {   # 引数: 条件 シード
  if [[ $1 == uniform ]]; then return; fi   # 一様縮小は元座標と同じ値になるので不要
  local out; out=$(eval_dir_of "$1" "$2")/deformed_eval
  local log=$out/eval_orig_sizes.log
  if [[ -f $log ]] && grep -q '^bbox（非一様縮小後の座標' "$log"; then
    echo "[変形後座標の評価] 完了済みなので飛ばす: $out"
    return
  fi
  mkdir -p "$out"
  python "$PROJ/tools/eval_deformed_orig_sizes.py" \
    --warp-dir "$(data_of "$1")/$EVAL_SPLIT" \
    --config "$(config_of "$1")" \
    --checkpoint "$(train_dir_of "$1" "$2")/epoch_${EPOCH}.pth" \
    --score-thr "$SCORE_THR" \
    --save-pred-dir "$out" \
    2>&1 | tee "$log"
}

# ---- まとめ ----------------------------------------------------------------
# 今回の引数だけでなく、同じ設定で終わっている条件・シードをすべて表にする
write_summary() {
  python "$SUMMARIZER" --root "$ROOT" --tag "$TAG" --setting "$SETTING" --epoch "$EPOCH" --eval-split "$EVAL_SPLIT"
}

# ---- 本体 ------------------------------------------------------------------
# シードごとに全条件を続けて学習する（途中で止めても、同じ回数ずつで比べられる）
for s in "${SEEDS[@]}"; do
  for c in "${CONDS[@]}"; do
    train_one "$c" "$s"
    if [[ $MODE == eval ]]; then      # train のときは学習だけで、最終評価はしない
      eval_orig "$c" "$s"
      eval_deformed "$c" "$s"
    fi
    write_summary > "$SUMMARY"        # 1条件終わるたびに更新する
  done
done

cat "$SUMMARY"
echo "すべて終わりました: $(date '+%F %T')"
echo "まとめ: $SUMMARY"