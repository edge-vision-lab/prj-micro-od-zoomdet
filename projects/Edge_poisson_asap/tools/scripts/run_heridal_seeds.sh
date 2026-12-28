#!/usr/bin/env bash
# ===========================================================================
# HERIDAL：条件（一様縮小・2-05・3-05 など）× 学習シード で、検出器の学習と評価をまとめて行う
#
# run_heridal_reseed.sh を一般化したもの。変更点:
#   - 条件を引数で選べる（一様縮小も可。一様縮小は変形後座標の評価を飛ばす）
#   - 学習の設定を base / clip から選べる
#       base : 今までと同じ設定
#       clip : base に勾配クリッピングを足す（1回の更新が大きくなりすぎるのを防ぐ）
#   - まとめに、val の mAP と、学習の損失（最後の値・途中の最大の跳ね上がり）を足した
#
# 使い方（workspace で）:
#   bash projects/Edge_poisson_asap/tools/scripts/run_heridal_seeds.sh <設定> "<条件 ...>" "<シード ...>"
#   例) bash .../run_heridal_seeds.sh clip "poisson_asap_2-05_cgp1" "1 3"
#       bash .../run_heridal_seeds.sh base "uniform poisson_asap_3-05_cgp1" "1 2 3"
#
# 条件の名前: config の yolox_tiny_heridal_<条件>.py と、変形データの data_ann/HERIDAL_<条件> に対応する
# 再実行    : 終わった学習・評価は飛ばす（base の 2-05 は run_heridal_reseed.sh の結果をそのまま使う）
# ===========================================================================
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo '使い方: bash run_heridal_seeds.sh <base|clip> "<条件 ...>" "<シード ...>"' >&2
  exit 1
fi
SETTING=$1
read -r -a CONDS <<< "$2"
read -r -a SEEDS <<< "$3"

# ---- 設定 -----------------------------------------------------------------
EPOCH=50                 # 評価に使うエポック（全条件で同じ。val や test の値では選ばない）
SCORE_THR=0.01           # 評価に使う検出のスコアの下限（今までと同じ）
CLIP_NORM=35             # clip のときの勾配の大きさの上限（mmdet の他の config でよく使われる値）

PROJ=projects/Edge_poisson_asap
ROOT=work_dirs/yolox_tiny_heridal
SUMMARY_DIR=$ROOT/seeds_summary
SUMMARY=$SUMMARY_DIR/summary_${SETTING}.log

TRAIN_OPTS=()            # 学習の設定ごとに足す引数
case $SETTING in
  base) TAG="" ;;
  clip) TAG="_clip"
        # 足すと、学習ログに更新前の勾配の大きさ（grad_norm）も出る
        TRAIN_OPTS=(optim_wrapper.clip_grad.max_norm="$CLIP_NORM" optim_wrapper.clip_grad.norm_type=2) ;;
  *) echo "エラー: 設定は base か clip にしてください: $SETTING" >&2; exit 1 ;;
esac

# 名前の決め方を1か所にまとめる（引数: 条件 [シード]）
config_of()    { echo "$PROJ/configs/yolox_tiny_heridal_$1.py"; }
data_of()      { echo "data_ann/HERIDAL_$1"; }
train_dir_of() { echo "$ROOT/$1${TAG}_trainseed$2"; }
eval_dir_of()  { echo "$ROOT/eval_$1${TAG}_trainseed$2"; }

# ---- 実行前の確認 ----------------------------------------------------------
if [[ ! -f tools/train.py || ! -d $PROJ ]]; then
  echo "エラー: workspace（tools/train.py がある場所）で実行してください" >&2
  exit 1
fi
for c in "${CONDS[@]}"; do
  [[ -f $(config_of "$c") ]] || { echo "エラー: config がありません: $(config_of "$c")" >&2; exit 1; }
  [[ $c == uniform ]] && continue      # 一様縮小は変形データを使わない
  for s in train val test; do
    [[ -f $(data_of "$c")/$s/annotations.json ]] || {
      echo "エラー: 変形データがありません: $(data_of "$c")/$s/annotations.json" >&2; exit 1; }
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

  echo "[学習] $1 設定$SETTING シード$2 開始: $(date '+%F %T')"
  python tools/train.py "$(config_of "$1")" \
    --auto-scale-lr \
    --work-dir "$dir" \
    ${resume[@]+"${resume[@]}"} \
    --cfg-options randomness.seed="$2" ${TRAIN_OPTS[@]+"${TRAIN_OPTS[@]}"} \
    2>&1 | tee -a "$dir/train.log"
}

# ---- 元座標の評価（test）-----------------------------------------------------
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

# ---- 変形後座標の評価（test）---------------------------------------------------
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
    --warp-dir "$(data_of "$1")/test" \
    --config "$(config_of "$1")" \
    --checkpoint "$(train_dir_of "$1" "$2")/epoch_${EPOCH}.pth" \
    --score-thr "$SCORE_THR" \
    --save-pred-dir "$out" \
    2>&1 | tee "$log"
}

# ---- まとめ ----------------------------------------------------------------
# 今回の引数だけでなく、同じ設定で終わっている条件・シードをすべて表にする
write_summary() {
  python - "$ROOT" "$TAG" "$SETTING" <<'PY'
import re, statistics as st, sys, time
from collections import defaultdict
from pathlib import Path

root, tag, setting = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
COLS = ["val mAP", "mAP", "mAP_50", "mAP_75", "mAP_m", "変形mAP", "変形75", "損失", "跳ね上がり"]


def read(path):
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def one_run(train_dir, eval_dir):
    """1回の学習の値をまとめる（読めない項目は None）"""
    r = dict.fromkeys(COLS)
    text = read(train_dir / "train.log")
    val = re.findall(r"Epoch\(val\) \[50\].*?coco/bbox_mAP: ([\d.]+)", text)
    if val:
        r["val mAP"] = float(val[-1])
    # エポックごとの平均の損失。跳ね上がりは、ウォームアップ（3エポック）の後で前のエポックより増えた量の最大
    per = defaultdict(list)
    for ep, v in re.findall(r"Epoch\(train\)\s+\[(\d+)\].*?\sloss: ([\d.]+)", text):
        per[int(ep)].append(float(v))
    loss = {ep: st.mean(v) for ep, v in per.items()}
    if 50 in loss:
        r["損失"] = loss[50]
        r["跳ね上がり"] = max([loss[e] - loss[e - 1] for e in loss if e > 4 and e - 1 in loss] + [0.0])
    hit = re.findall(r"bbox_mAP_copypaste:\s*([-\d. ]+)", read(eval_dir / "eval.log"))
    if hit:   # 並びは mAP, 50, 75, s, m, l。small と large は test に5個ずつしかないので載せない
        v = [float(x) for x in hit[-1].split()]
        r.update({"mAP": v[0], "mAP_50": v[1], "mAP_75": v[2], "mAP_m": v[4]})
    hit = re.findall(r"^bbox（非一様縮小後の座標.*$", read(eval_dir / "deformed_eval/eval_orig_sizes.log"), re.M)
    if hit:
        f = dict(re.findall(r"(mAP\w*) (-?[\d.]+)", hit[-1]))
        r["変形mAP"], r["変形75"] = float(f["mAP"]), float(f["mAP_75"])
    return r


# フォルダ名 <条件><設定の印>_trainseed<シード> から条件とシードを取り出す
runs = defaultdict(dict)
for d in root.glob("*_trainseed*"):
    if d.name.startswith("eval_") or not (d / "epoch_50.pth").is_file():
        continue
    name, seed = d.name.rsplit("_trainseed", 1)
    if name.endswith("_clip") != (tag == "_clip"):
        continue
    cond = name[:-len(tag)] if tag else name
    runs[cond][int(seed)] = one_run(d, root / f"eval_{d.name}")

print("作成:", time.strftime("%F %T"), "/ 学習の設定:", setting)
print("値は50エポック目。val mAP 以外の mAP は test。「変形」は変形後座標での評価")
print("損失 = 50エポック目の学習の損失、跳ね上がり = 損失が前のエポックより増えた量の最大（4エポック目以降）")
for cond in sorted(runs):
    print(f"\n######## {cond}（{len(runs[cond])}回） ########")
    print("シード | " + " | ".join(COLS))
    rows = runs[cond]
    fmt = lambda x: "-" if x is None else f"{x:.3f}"
    for s in sorted(rows):
        print(f"{s} | " + " | ".join(fmt(rows[s][c]) for c in COLS))
    values = {c: [r[c] for r in rows.values() if r[c] is not None] for c in COLS}
    print("平均 | " + " | ".join(fmt(st.mean(values[c]) if values[c] else None) for c in COLS))
    print("標準偏差 | " + " | ".join(fmt(st.stdev(values[c]) if len(values[c]) > 1 else None) for c in COLS))
PY
}

# ---- 本体 ------------------------------------------------------------------
# シードごとに全条件を続けて学習する（途中で止めても、同じ回数ずつで比べられる）
for s in "${SEEDS[@]}"; do
  for c in "${CONDS[@]}"; do
    train_one "$c" "$s"
    eval_orig "$c" "$s"
    eval_deformed "$c" "$s"
    write_summary > "$SUMMARY"      # 1条件終わるたびに更新する
  done
done

cat "$SUMMARY"
echo "すべて終わりました: $(date '+%F %T')"
echo "まとめ: $SUMMARY"