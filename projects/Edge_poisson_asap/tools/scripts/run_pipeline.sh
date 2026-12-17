#!/usr/bin/env bash
# =============================================================================
# run_pipeline.sh : データセット作成(train/val/test) → 学習 → 評価 を順に自動実行する
#
#   使い方: bash run_pipeline.sh <実験変数ファイル(exp_xxx.sh)>
#   実行場所: どこからでもよい（中で workspace/ に移動する）
#   ログ:
#     データ作成   → ${DATA_WARP}/<split>/make_dataset.log（作成スクリプト自身が書く）
#     学習         → ${TRAIN_DIR}/train.log
#     評価         → ${EVAL_DIR}/eval.log
#     変形後の評価 → ${EVAL_DIR}/deformed_eval/eval_orig_sizes.log
#     全体の流れ   → ${TRAIN_DIR}/pipeline.log（各段階の開始・終了時刻と実行コマンド）
#     結果のまとめ → ${EVAL_DIR}/summary.log（裏返りの枚数と各 mAP の行を抜き出したもの）
#
# 変更（前の版から）
#   - 実際のコマンドに合わせた: make_deformed_dataset.py の引数、test.py の --cfg-options、
#     eval_deformed_orig_sizes.py による変形後の座標での評価（段階名 deformed）を追加
#   - データ作成は作成スクリプト自身が make_dataset.log に書くので、tee は付けない（二重になるため）
#   - データ作成のログから裏返りのあった画像の枚数を読み、MAX_FOLD_IMAGES を超えたら止める
#   - 最後に summary.log へ結果の行を集める
# =============================================================================

# どこかのコマンドが失敗したら止める。pipefail は「cmd | tee」の cmd 側の失敗も拾うため
set -euo pipefail

# ---- 環境ごとに固定の値（ここは実験ごとには変えない）------------------------
WORKSPACE="/home/saito-rina/workspace"
PROJ="projects/Edge_poisson_asap"
GEN_SCRIPT="${PROJ}/tools/make_deformed_dataset.py"
DEFORMED_EVAL_SCRIPT="${PROJ}/tools/eval_deformed_orig_sizes.py"

# -----------------------------------------------------------------------------
# log_step : 全体ログ(pipeline.log)に時刻つきで1行書く（時刻はコンテナの UTC）
# -----------------------------------------------------------------------------
log_step() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S') UTC] $*" | tee -a "${PIPELINE_LOG}"
}

# -----------------------------------------------------------------------------
# run_logged : コマンドを pipeline.log に記録してから実行し、出力を .log に tee で残す
#   引数1: ログファイル、引数2以降: 実行するコマンド
# -----------------------------------------------------------------------------
run_logged() {
    local logfile="$1"; shift
    mkdir -p "$(dirname "${logfile}")"
    log_step "RUN: $* (log: ${logfile})"
    echo "# CMD: $*" > "${logfile}"   # どの条件で動かしたか後で追えるよう、先頭にコマンドを残す
    "$@" 2>&1 | tee -a "${logfile}"
}

# -----------------------------------------------------------------------------
# check_inputs : 実行前の確認（パスの存在、config が DATA_WARP を指しているか）
# -----------------------------------------------------------------------------
check_inputs() {
    [[ -f "${CONFIG}" ]] || { echo "CONFIG がない: ${CONFIG}"; exit 1; }
    if [[ "${MODE}" == "warp" ]] && ! grep -q "$(basename "${DATA_WARP}")" "${CONFIG}"; then
        # データセット名の取り違え（例: mean3 の有無）を学習前に見つけるため。_base_ 側で指定しているなら無視してよい
        echo "警告: CONFIG に DATA_WARP の名前 $(basename "${DATA_WARP}") が見つからない"
        read -r -p "続けますか？ [y/N] " ans
        [[ "${ans}" == "y" ]] || exit 1
    fi
    if ! grep -q "auto_scale_lr" "${CONFIG}"; then
        echo "警告: CONFIG に auto_scale_lr が見つからない（_base_ 側にあるなら無視してよい）"
    fi
}

# -----------------------------------------------------------------------------
# split_is_done : その split の変形データセットが完成しているか
#   annotations.json と settings.json は全画像の処理後に書かれるので、両方あれば完成とみなす
# -----------------------------------------------------------------------------
split_is_done() {
    [[ -f "${DATA_WARP}/$1/annotations.json" && -f "${DATA_WARP}/$1/settings.json" ]]
}

# -----------------------------------------------------------------------------
# fold_images : make_dataset.log の最後の実行から「裏返りのあった画像」の枚数を読む
#   （ログは追記なので、最後に出た行を使う）
# -----------------------------------------------------------------------------
fold_images() {
    grep "裏返りのあった画像:" "${DATA_WARP}/$1/make_dataset.log" | tail -1 \
        | sed -E 's/.*: ([0-9]+) 枚.*/\1/'
}

# -----------------------------------------------------------------------------
# make_split : 1つの split の変形データセットを作る
#   引数: split名, 元画像ディレクトリ, 元アノテーション
# -----------------------------------------------------------------------------
make_split() {
    local split="$1" img_dir="$2" ann="$3"
    if [[ -z "${img_dir}" ]]; then
        log_step "SKIP data(${split}): IMG_DIR が空"; return 0
    fi
    if [[ "${FORCE_REGEN}" != "1" ]] && split_is_done "${split}"; then
        log_step "SKIP data(${split}): 作成済み"; return 0
    fi

    # 逆写像は評価で使う split だけ保存する（train には不要で、容量も大きいため）
    local mesh=()
    if [[ " ${MESH_SPLITS} " == *" ${split} "* ]]; then mesh=(--save-mesh); fi

    log_step "RUN: data(${split}) (log: ${DATA_WARP}/${split}/make_dataset.log)"
    python "${GEN_SCRIPT}" \
        --ann "${ann}" --img-dir "${img_dir}" --out-dir "${DATA_WARP}/${split}" \
        --workers "${GEN_WORKERS}" "${mesh[@]}" "${GEN_ARGS[@]}"
    log_step "DONE data(${split}): 裏返りのあった画像 $(fold_images "${split}") 枚"
}

# -----------------------------------------------------------------------------
# check_folds : 裏返りのあった画像が MAX_FOLD_IMAGES を超えていたら学習の前で止める
# -----------------------------------------------------------------------------
check_folds() {
    if [[ -z "${MAX_FOLD_IMAGES}" ]]; then return 0; fi
    local split n
    for split in train val; do
        split_is_done "${split}" || continue
        n="$(fold_images "${split}")"
        if (( n > MAX_FOLD_IMAGES )); then
            log_step "STOP: ${split} の裏返りのあった画像 ${n} 枚 > ${MAX_FOLD_IMAGES} 枚"
            exit 1
        fi
    done
}

# -----------------------------------------------------------------------------
# stage_data : train と val を先に作り、test は（指定があれば）学習と並行して裏で作る
#   裏で動かしたときのプロセス番号を TEST_PID に入れる
# -----------------------------------------------------------------------------
stage_data() {
    make_split train "${IMG_DIR_TRAIN}" "${ANN_TRAIN}"
    make_split val   "${IMG_DIR_VAL}"   "${ANN_VAL}"
    check_folds
    if [[ "${PARALLEL_TEST_GEN}" == "1" ]] && has_stage train; then
        make_split test "${IMG_DIR_TEST}" "${ANN_TEST}" > /dev/null 2>&1 &
        TEST_PID=$!
        log_step "test のデータ作成を裏で開始 (pid=${TEST_PID})"
    else
        make_split test "${IMG_DIR_TEST}" "${ANN_TEST}"
    fi
}

# -----------------------------------------------------------------------------
# stage_train : 学習（tools/train.py）
#   auto-scale-lr は config に書く方針だが、付け忘れた config でも効くよう --auto-scale-lr も付ける
#   （config の auto_scale_lr を有効にするだけなので二重にはかからない）
# -----------------------------------------------------------------------------
stage_train() {
    local opts=()
    if (( ${#TRAIN_CFG_OPTS[@]} > 0 )); then opts=(--cfg-options "${TRAIN_CFG_OPTS[@]}"); fi
    run_logged "${TRAIN_DIR}/train.log" \
        python tools/train.py "${CONFIG}" \
            --auto-scale-lr --work-dir "${TRAIN_DIR}" "${opts[@]}"
}

# -----------------------------------------------------------------------------
# stage_eval : 元の座標での評価（tools/test.py）。検出結果は ${EVAL_DIR}/results.bbox.json に出る
# -----------------------------------------------------------------------------
stage_eval() {
    [[ -f "${CKPT}" ]] || { echo "CKPT がない: ${CKPT}"; exit 1; }
    run_logged "${EVAL_DIR}/eval.log" \
        python tools/test.py "${CONFIG}" "${CKPT}" \
            --work-dir "${EVAL_DIR}" \
            --cfg-options \
                test_evaluator.outfile_prefix="${EVAL_DIR}/results" \
                model.test_cfg.score_thr="${SCORE_THR}" \
                test_dataloader.num_workers=0 test_dataloader.persistent_workers=False \
                "${TEST_CFG_OPTS[@]}"
}

# -----------------------------------------------------------------------------
# stage_deformed : 変形後の座標での評価（サイズ区分は元画像のもの）
#   --warp-dir は DATA_WARP から作るので、データ作成と評価でデータセット名が食い違わない
# -----------------------------------------------------------------------------
stage_deformed() {
    [[ -f "${CKPT}" ]] || { echo "CKPT がない: ${CKPT}"; exit 1; }
    local out="${EVAL_DIR}/deformed_eval"
    mkdir -p "${out}"
    run_logged "${out}/eval_orig_sizes.log" \
        python "${DEFORMED_EVAL_SCRIPT}" \
            --warp-dir "${DATA_WARP}/${EVAL_SPLIT}" \
            --config "${CONFIG}" --checkpoint "${CKPT}" \
            --score-thr "${SCORE_THR}" --save-pred-dir "${out}"
}

# -----------------------------------------------------------------------------
# summarize : 各ログから結果の行だけを抜き出して summary.log にまとめる（ログがない段階は飛ばす）
# -----------------------------------------------------------------------------
summarize() {
    local s="${EVAL_DIR}/summary.log" split
    mkdir -p "${EVAL_DIR}"
    {
        echo "# exp: ${EXP_FILE}"
        echo "# ckpt: ${CKPT}"
        if [[ "${MODE}" == "warp" ]]; then
            for split in train val test; do
                [[ -f "${DATA_WARP}/${split}/make_dataset.log" ]] || continue
                echo "[data ${split}] 裏返りのあった画像 $(fold_images "${split}") 枚"
            done
        fi
        # mmengine の評価結果は「bbox_mAP_copypaste: mAP mAP_50 mAP_75 s m l」の形で出る
        [[ -f "${TRAIN_DIR}/train.log" ]] && \
            echo "[train val 最終] $(grep 'bbox_mAP_copypaste' "${TRAIN_DIR}/train.log" | tail -1 | sed 's/.*copypaste: //')"
        [[ -f "${EVAL_DIR}/eval.log" ]] && \
            echo "[eval 元の座標]  $(grep 'bbox_mAP_copypaste' "${EVAL_DIR}/eval.log" | tail -1 | sed 's/.*copypaste: //')"
        [[ -f "${EVAL_DIR}/deformed_eval/eval_orig_sizes.log" ]] && \
            echo "[eval 変形後]    $(grep '^bbox（' "${EVAL_DIR}/deformed_eval/eval_orig_sizes.log" | tail -1)"
        true   # 最後の [[ ]] が偽でも set -e で止まらないように
    } | tee "${s}"
}

# -----------------------------------------------------------------------------
# record_conditions : 実験条件を残す（変数ファイルのコピーと git のコミット）
# -----------------------------------------------------------------------------
record_conditions() {
    mkdir -p "${TRAIN_DIR}" "${EVAL_DIR}"
    cp "${EXP_FILE}" "${TRAIN_DIR}/exp_vars.sh"
    {
        echo "exp file : ${EXP_FILE}"
        echo "git      : $(git rev-parse --short HEAD 2>/dev/null || echo 'N/A')"
        echo "git dirty: $(git status --porcelain 2>/dev/null | wc -l) files"
    } >> "${PIPELINE_LOG}"
}

# -----------------------------------------------------------------------------
# has_stage : STAGES に指定の段階が含まれているか
# -----------------------------------------------------------------------------
has_stage() {
    [[ " ${STAGES} " == *" $1 "* ]]
}

# =============================================================================
# メイン処理
# =============================================================================
main() {
    EXP_FILE="$(realpath "$1")"
    cd "${WORKSPACE}"
    # shellcheck disable=SC1090
    source "${EXP_FILE}"   # 実験ごとの変数を読み込む

    mkdir -p "${TRAIN_DIR}"
    PIPELINE_LOG="${TRAIN_DIR}/pipeline.log"
    TEST_PID=""
    log_step "===== START (MODE=${MODE}, STAGES=${STAGES}) ====="
    record_conditions
    check_inputs

    # 非一様縮小は自作の評価クラスを custom_imports で読むので、そのパスを通す
    if [[ "${MODE}" == "warp" ]]; then
        export PYTHONPATH="${PROJ}:${PYTHONPATH:-}"
        if has_stage data; then stage_data; fi
    fi
    if has_stage train; then stage_train; fi

    # 裏で作っていた test の完成を待つ（失敗していたらここで止まる）
    if [[ -n "${TEST_PID}" ]]; then
        wait "${TEST_PID}"
        log_step "test のデータ作成が終了"
    fi

    if has_stage eval; then stage_eval; fi
    if [[ "${MODE}" == "warp" ]] && has_stage deformed; then stage_deformed; fi
    summarize
    log_step "===== DONE ====="
}

if [[ $# -ne 1 ]]; then
    echo "usage: bash run_pipeline.sh <exp_vars.sh>"
    exit 1
fi
main "$1"