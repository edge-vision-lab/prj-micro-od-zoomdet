#!/usr/bin/env bash
# ===========================================================================
# HERIDAL 2-05：再学習（run_heridal_reseed.sh）の値が1回目より低い理由を調べる
#
# 1. 学習の条件  : 環境（GPU・PyTorch）、シード、読み込んだ重み、学習率、config の違い、
#                  変形データと config ファイルの更新日時
# 2. 学習の経過  : エポックごとの学習の損失と val の mAP
# 3. 評価の確認  : 1回目の重みを、再学習と同じコマンドで今もう一度評価する
#                  （1回目と同じ値が出れば評価は正しく、原因は学習側にある）
#
# 新しい学習はしない。1回目の結果のフォルダには書き込まない
# 実行: workspace で  bash projects/Edge_poisson_asap/tools/scripts/check_heridal_reseed.sh
# 結果: work_dirs/yolox_tiny_heridal/reseed_2-05/check.log
# ===========================================================================
set -euo pipefail

PROJ=projects/Edge_poisson_asap
ROOT=work_dirs/yolox_tiny_heridal
OUT=$ROOT/reseed_2-05
MAPS=(cgp1 cgp_s44)
SEEDS=(1 2 3)

if [[ ! -f tools/test.py || ! -d $PROJ ]]; then
  echo "エラー: workspace（tools/test.py がある場所）で実行してください" >&2
  exit 1
fi
export PYTHONPATH=$PROJ:${PYTHONPATH:-}   # 評価クラス OriginalCoordsCocoMetric を読み込むため
export PYTHONUNBUFFERED=1
mkdir -p "$OUT"

# ---- 1. 学習の条件 と 2. 学習の経過 -------------------------------------------
compare_training() {
  python - "$ROOT" "$PROJ" "${MAPS[*]}" "${SEEDS[*]}" <<'PY'
import re, runpy, sys, time
from collections import defaultdict
from pathlib import Path

root, proj = Path(sys.argv[1]), Path(sys.argv[2])
maps, seeds = sys.argv[3].split(), sys.argv[4].split()


def train_logs(work_dir):
    """学習のログだけを古い順に返す（同じフォルダに test のログもあるため、学習の行の有無で見分ける）"""
    logs = [p for p in sorted(work_dir.glob("*/*.log"))
            if "Epoch(train)" in p.read_text(encoding="utf-8", errors="replace")]
    return logs


def first(pattern, text):
    """最初に見つかった値（無ければ「見つからない」）"""
    m = re.search(pattern, text, re.M)
    return m.group(1).strip() if m else "見つからない"


def flatten(value, key=""):
    """入れ子の設定を {"a.b.0.c": 値} の形に開く（違う項目だけを取り出すため）"""
    if isinstance(value, dict) and value:
        return {k: v for name, x in value.items() for k, v in flatten(x, f"{key}.{name}" if key else str(name)).items()}
    if isinstance(value, (list, tuple)) and value:
        return {k: v for i, x in enumerate(value) for k, v in flatten(x, f"{key}.{i}").items()}
    return {key: value}


def load_config(log):
    """学習を始めたときに保存された config（後から test で上書きされない場所のもの）"""
    path = log.parent / "vis_data" / "config.py"
    if not path.is_file():
        return None
    return flatten({k: v for k, v in runpy.run_path(str(path)).items() if not k.startswith("__")})


def stamp(path):
    return time.strftime("%F %T", time.localtime(path.stat().st_mtime)) if path.is_file() else "ファイルなし"


for m in maps:
    print(f"\n{'=' * 20} {m} {'=' * 20}")
    runs = {"1回目": root / f"poisson_asap_2-05_{m}"}
    runs.update({f"seed{s}": root / f"poisson_asap_2-05_{m}_trainseed{s}" for s in seeds})
    logs = {name: train_logs(d) for name, d in runs.items()}

    print("\n--- 学習の条件 ---")
    for name, found in logs.items():
        if not found:
            print(f"[{name}] 学習のログが見つからない: {runs[name]}")
            continue
        text = "".join(p.read_text(encoding="utf-8", errors="replace") for p in found)
        print(f"[{name}] ログ: {', '.join(str(p) for p in found)}")
        print(f"    GPU: {first(r'^ *GPU [^:]*: (.*)$', text)} / PyTorch: {first(r'^ *PyTorch: (.*)$', text)}")
        print(f"    シード: {first(r'^ *seed: (.*)$', text)} / 学習率の自動調整: {first(r'(LR has been .*)$', text)}")
        print(f"    読み込んだ重み: {first(r'(Load checkpoint from .*|Loads checkpoint by .*)$', text)}")
        lrs = [float(x) for x in re.findall(r"Epoch\(train\).*? lr: ([\d.e+-]+)", text)]
        print(f"    実際の学習率の最大: {max(lrs):.3e} / 警告の行数: {len(re.findall(r' - WARNING - ', text))}")

    print("\n--- 1回目との config の違い（保存先とシードは除く）---")
    base = load_config(logs["1回目"][-1]) if logs["1回目"] else None
    for name in list(runs)[1:]:
        new = load_config(logs[name][-1]) if logs[name] else None
        if base is None or new is None:
            print(f"[{name}] 比べられない（vis_data/config.py が見つからない）")
            continue
        diff = [k for k in sorted(base.keys() | new.keys())
                if base.get(k, "（なし）") != new.get(k, "（なし）") and not k.startswith(("work_dir", "randomness"))]
        print(f"[{name}] 違う項目: {len(diff)}個")
        for k in diff:
            print(f"    {k}: {base.get(k, '（なし）')} -> {new.get(k, '（なし）')}")

    print("\n--- ファイルの更新日時（1回目の学習より後なら、途中で変わっている）---")
    print("  1回目の学習のログのフォルダ:", logs["1回目"][-1].parent.name if logs["1回目"] else "なし")
    for p in [Path(f"data_ann/HERIDAL_poisson_asap_2-05_{m}/{s}/annotations.json") for s in ("train", "val", "test")] + \
             [proj / f"configs/yolox_tiny_heridal_poisson_asap_2-05_{m}.py", proj / "configs/yolox_tiny_heridal_uniform.py"]:
        print(f"  {stamp(p)}  {p}")

    # エポックごとの平均の損失と、val の mAP を並べる
    loss, val = defaultdict(dict), defaultdict(dict)
    for name, found in logs.items():
        text = "".join(p.read_text(encoding="utf-8", errors="replace") for p in found)
        per_epoch = defaultdict(list)
        for ep, v in re.findall(r"Epoch\(train\)\s+\[(\d+)\].*?\sloss: ([\d.]+|nan)", text):
            per_epoch[int(ep)].append(float(v))
        for ep, v in per_epoch.items():
            loss[ep][name] = sum(v) / len(v)
        for ep, v in re.findall(r"Epoch\(val\) \[(\d+)\].*?coco/bbox_mAP: ([\d.]+)", text):
            val[int(ep)][name] = float(v)
    for title, table, epochs in [("学習の損失（エポックの平均）", loss, [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]),
                                 ("val の mAP（元座標）", val, sorted(val))]:
        print(f"\n--- {title} ---")
        print(f"{'epoch':>6}" + "".join(f"{('run1' if n == '1回目' else n):>9}" for n in runs))
        for ep in epochs:
            print(f"{ep:>6}" + "".join(f"{table[ep][n]:>9.3f}" if n in table.get(ep, {}) else f"{'-':>9}" for n in runs))
PY
}

# ---- 3. 評価の確認 -----------------------------------------------------------
reeval_first_run() {   # 引数: マップ名
  local out=$OUT/reeval_first_$1
  mkdir -p "$out"
  # 引数は run_heridal_reseed.sh の eval_orig と同じ。重みだけが1回目のもの
  python tools/test.py "$PROJ/configs/yolox_tiny_heridal_poisson_asap_2-05_$1.py" \
    "$ROOT/poisson_asap_2-05_$1/epoch_50.pth" \
    --work-dir "$out" \
    --cfg-options \
      test_evaluator.outfile_prefix="$out/results" \
      model.test_cfg.score_thr=0.01 \
      test_dataloader.num_workers=0 test_dataloader.persistent_workers=False \
    > "$out/eval.log" 2>&1 || { echo "  $1: 評価に失敗。$out/eval.log を確認してください"; return 0; }
  echo "  $1: $(grep -o 'bbox_mAP_copypaste:.*' "$out/eval.log" | tail -n 1)"
}

main() {
  echo "作成: $(date '+%F %T')"
  compare_training
  echo
  echo "==================== 1回目の重みを今もう一度評価 ===================="
  echo "（並び: mAP mAP_50 mAP_75 mAP_s mAP_m mAP_l。1回目の mAP は cgp1 0.386、cgp_s44 0.344）"
  for m in "${MAPS[@]}"; do reeval_first_run "$m"; done
}

main 2>&1 | tee "$OUT/check.log"
echo "保存先: $OUT/check.log"