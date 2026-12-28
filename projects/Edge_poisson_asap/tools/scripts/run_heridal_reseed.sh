#!/usr/bin/env bash
# ===========================================================================
# HERIDAL 2-05：CGP の遺伝子 cgp1（CGPシード42）と cgp_s44（CGPシード44）で、
#               検出器（YOLOX-tiny）を乱数シードを変えて学習し直す
#
# 目的  : 1回目の差（元座標 mAP 0.386 と 0.344）が、学習のばらつきかどうかを確かめる
# 変える: 検出器の学習の乱数シードだけ（変形データ・config・エポック数は1回目と同じ）
#         CGP の進化計算と変形データの作成はやり直さない
# 流れ  : 学習（50エポック）→ test を元座標で評価 → test を変形後座標で評価 → まとめ
#
# 元にしたもの: run_sds_reseed.sh（学習・変形後座標の評価）、
#               run_pipeline.sh の stage_eval（元座標の評価）
#
# 実行  : workspace で  bash projects/Edge_poisson_asap/tools/scripts/run_heridal_reseed.sh
# 再実行: 終わった学習・評価は飛ばす。途中で止まった学習は、最後に保存した重みから再開する
# ===========================================================================
set -euo pipefail

# ---- 設定 -----------------------------------------------------------------
SEEDS=(1 2 3)            # 検出器の学習の乱数シード（CGP のシード 42・44 とは別のもの）
MAPS=(cgp1 cgp_s44)      # cgp1 = CGPシード42の遺伝子、cgp_s44 = CGPシード44の遺伝子
EPOCH=50                 # 評価に使うエポック（1回目と同じ。val の値では選ばない）
SCORE_THR=0.01           # 評価に使う検出のスコアの下限（1回目と同じ）

PROJ=projects/Edge_poisson_asap
ROOT=work_dirs/yolox_tiny_heridal
SUMMARY_DIR=$ROOT/reseed_2-05
SUMMARY=$SUMMARY_DIR/summary.log

# 名前の決め方を1か所にまとめる（引数: マップ名 [学習シード]）
config_of()    { echo "$PROJ/configs/yolox_tiny_heridal_poisson_asap_2-05_$1.py"; }
data_of()      { echo "data_ann/HERIDAL_poisson_asap_2-05_$1"; }
train_dir_of() { echo "$ROOT/poisson_asap_2-05_$1_trainseed$2"; }
eval_dir_of()  { echo "$ROOT/eval_poisson_asap_2-05_$1_trainseed$2"; }

# ---- 実行前の確認 ----------------------------------------------------------
if [[ ! -f tools/train.py || ! -d $PROJ ]]; then
  echo "エラー: workspace（tools/train.py がある場所）で実行してください" >&2
  exit 1
fi
for m in "${MAPS[@]}"; do
  for f in "$(config_of "$m")" "$(data_of "$m")"/{train,val,test}/annotations.json; do
    [[ -f $f ]] || { echo "エラー: ファイルがありません: $f" >&2; exit 1; }
  done
  # config が別の変形データを指していないか（取り違えの防止）
  grep -q "$(data_of "$m")/" "$(config_of "$m")" || {
    echo "エラー: $(config_of "$m") に $(data_of "$m")/ が書かれていません" >&2; exit 1; }
done

export PYTHONPATH=$PROJ:${PYTHONPATH:-}   # 評価クラス OriginalCoordsCocoMetric を読み込むため
export PYTHONUNBUFFERED=1                 # tee に通しても、ログがすぐ書き出されるようにする
mkdir -p "$SUMMARY_DIR"

# ---- 学習 ------------------------------------------------------------------
train_one() {   # 引数: マップ名 学習シード
  local dir; dir=$(train_dir_of "$1" "$2")
  if [[ -f $dir/epoch_${EPOCH}.pth ]]; then
    echo "[学習] 完了済みなので飛ばす: $dir"
    return
  fi
  mkdir -p "$dir"
  local resume=()
  if [[ -f $dir/last_checkpoint ]]; then resume=(--resume); fi   # 途中で止まった場合だけ再開

  echo "[学習] $1 学習シード$2 開始: $(date '+%F %T')"
  python tools/train.py "$(config_of "$1")" \
    --auto-scale-lr \
    --work-dir "$dir" \
    ${resume[@]+"${resume[@]}"} \
    --cfg-options randomness.seed="$2" \
    2>&1 | tee -a "$dir/train.log"
}

# ---- 元座標の評価（test）-----------------------------------------------------
eval_orig() {   # 引数: マップ名 学習シード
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

# ---- 変形後座標の評価（test）---------------------------------------------------
eval_deformed() {   # 引数: マップ名 学習シード
  local out; out=$(eval_dir_of "$1" "$2")/deformed_eval
  local log=$out/eval_orig_sizes.log
  if [[ -f $log ]] && grep -q '^bbox（非一様縮小後の座標' "$log"; then
    echo "[変形後座標の評価] 完了済みなので飛ばす: $out"
    return
  fi
  mkdir -p "$out"
  python "$PROJ/tools/eval_deformed_orig_sizes.py" \
    --warp-dir "$(data_of "$1")/test" \
    --config "$(config_of "$1")" \
    --checkpoint "$(train_dir_of "$1" "$2")/epoch_${EPOCH}.pth" \
    --score-thr "$SCORE_THR" \
    --save-pred-dir "$out" \
    2>&1 | tee "$log"
}

# ---- まとめ ----------------------------------------------------------------
# 評価ログから値を集め、学習ごとの値・平均・標準偏差・差（cgp_s44 − cgp1）を表にする。
# small と large は test に5個ずつしかないので載せない
write_summary() {
  python - "$ROOT" "${SEEDS[*]}" "${MAPS[*]}" <<'PY'
import re, statistics as st, sys, time
from pathlib import Path

root, seeds, maps = Path(sys.argv[1]), sys.argv[2].split(), sys.argv[3].split()
KEYS = ["mAP", "mAP_50", "mAP_75", "mAP_m"]


def read_orig(log):
    """元座標: bbox_mAP_copypaste の行（mAP, 50, 75, s, m, l の順）を読む"""
    hit = re.findall(r"bbox_mAP_copypaste:\s*([-\d. ]+)", log.read_text(encoding="utf-8")) if log.is_file() else []
    if not hit:
        return None
    v = [float(x) for x in hit[-1].split()]
    return dict(zip(KEYS, [v[0], v[1], v[2], v[4]]))


def read_deformed(log):
    """変形後座標: 「bbox（非一様縮小後の座標…）: mAP 0.394, mAP_50 0.679, …」の行を読む"""
    hit = re.findall(r"^bbox（非一様縮小後の座標.*$", log.read_text(encoding="utf-8"), re.M) if log.is_file() else []
    if not hit:
        return None
    found = dict(re.findall(r"(mAP\w*) (-?[\d.]+)", hit[-1]))
    return {k: float(found[k]) for k in KEYS}


def line(name, values, fmt="{:.3f}"):
    return f"{name:<20}" + "".join(f"{fmt.format(v):>9}" for v in values)


print("作成:", time.strftime("%F %T"))
for title, reader, sub in [("元座標", read_orig, "eval.log"),
                           ("変形後座標", read_deformed, "deformed_eval/eval_orig_sizes.log")]:
    print(f"\n######## {title}（test, 50エポック） ########")
    print(f"{'':<20}" + "".join(f"{k:>9}" for k in KEYS))
    res = {(m, s): reader(root / f"eval_poisson_asap_2-05_{m}_trainseed{s}" / sub) for m in maps for s in seeds}
    for m in maps:
        got = [res[m, s] for s in seeds if res[m, s]]
        for s in seeds:
            if res[m, s]:
                print(line(f"{m} seed{s}", [res[m, s][k] for k in KEYS]))
        if got:
            print(line(f"{m} 平均", [st.mean(r[k] for r in got) for k in KEYS]))
        if len(got) > 1:
            print(line(f"{m} 標準偏差", [st.stdev(r[k] for r in got) for k in KEYS]))
        print()
    # 両方の遺伝子で終わっているシードだけで差を出す
    a, b = maps
    pairs = [s for s in seeds if res[a, s] and res[b, s]]
    print(f"差（{b} − {a}）")
    for s in pairs:
        print(line(f"  seed{s}", [res[b, s][k] - res[a, s][k] for k in KEYS], "{:+.3f}"))
    if pairs:
        print(line("  平均の差", [st.mean(res[b, s][k] - res[a, s][k] for s in pairs) for k in KEYS], "{:+.3f}"))
PY
}

# ---- 本体 ------------------------------------------------------------------
# シードごとに2つの遺伝子を続けて学習する（途中で止めても、同じ回数ずつで比べられる）
for s in "${SEEDS[@]}"; do
  for m in "${MAPS[@]}"; do
    train_one "$m" "$s"
    eval_orig "$m" "$s"
    eval_deformed "$m" "$s"
    write_summary > "$SUMMARY"      # 1条件終わるたびに更新する
  done
done

cat "$SUMMARY"
echo "すべて終わりました: $(date '+%F %T')"
echo "まとめ: $SUMMARY"