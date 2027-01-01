#!/usr/bin/env bash
# ===========================================================================
# HERIDAL：マップの比較に使う変形データを、全条件まとめて作る（学習はしない）
#
# 使い方（workspace で）:
#   bash projects/Edge_poisson_asap/tools/scripts/make_heridal_map_data.sh            # 下の6条件
#   bash .../make_heridal_map_data.sh "poisson_asap_2-05_cgp_s42"                     # 条件を選ぶ
#
# 途中で止めても、もう一度実行すれば、できている split は飛ばす（エッジだけは毎回作り直す）
# 最後に、作ったデータの設定と遺伝子を、比較の基準（cgp_s44）と突き合わせて表示する
# ログ: work_dirs/yolox_tiny_heridal/map_data/make_data.log
# ===========================================================================
set -euo pipefail

# cgp_s44 は作成済みなので入れない
DEFAULT_CONDS="poisson_asap_2-05_cgp_isl2_s42 poisson_asap_2-05_cgp_isl2_s43 poisson_asap_2-05_cgp_isl2_s44
poisson_asap_2-05_cgp_s42 poisson_asap_2-05_cgp_s43 poisson_asap_2-05_map1"
CONDS=(${1:-$DEFAULT_CONDS})           # 空白と改行で区切って配列にする

SCRIPTS=projects/Edge_poisson_asap/tools/scripts
REF=poisson_asap_2-05_cgp_s44          # 設定を比べる基準
LOG_DIR=work_dirs/yolox_tiny_heridal/map_data

if [[ ! -f tools/train.py || ! -f $SCRIPTS/run_pipeline.sh ]]; then
  echo "エラー: workspace（tools/train.py がある場所）で実行してください" >&2
  exit 1
fi
mkdir -p "$LOG_DIR"

# ---- できたデータの確認 -------------------------------------------------------
# 基準と違う設定をすべて表示する（マップと出力先の項目だけが違えば正しい）。遺伝子の取り違えも調べる
check_data() {   # 引数: 条件 ...
  python - "$REF" "$@" <<'PY'
import json, re, sys
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def expected_genome(cond):
    """条件の名前から、使うはずの遺伝子のパスを決める（エッジは None）"""
    m = re.fullmatch(r"poisson_asap_2-05_cgp_(isl2_)?s(\d+)", cond)
    if m is None:
        return None
    middle = "_b1.5_isl2_t50" if m[1] else ""
    return Path(f"work_dirs/CGP/HERIDAL/HERIDAL_learned_a1.2_cw0{middle}_s{m[2]}/best_val_genome.json")


ref, conds = sys.argv[1], sys.argv[2:]
for cond in [ref] + [c for c in conds if c != ref]:
    print(f"\n######## {cond} ########")
    genome = expected_genome(cond)
    for split in ("train", "val", "test"):
        d = Path(f"data_ann/HERIDAL_{cond}/{split}")
        ann, now, base = load(d / "annotations.json"), load(d / "settings.json"), \
            load(Path(f"data_ann/HERIDAL_{ref}/{split}/settings.json"))
        if ann is None or now is None:
            print(f"[{split}] 警告: データがそろっていません: {d}")
            continue
        print(f"[{split}] 画像 {len(ann['images'])} 枚、物体 {len(ann['annotations'])} 個")
        if genome is not None:
            same = load(d / "cgp_genome.json") == load(genome)
            print(f"  遺伝子: {'OK' if same else '警告: 想定と違います'}（{genome}）")
        if base is None:
            print("  警告: 基準の settings.json がないので、設定を比べられません")
        elif cond != ref:
            for key in sorted(set(base) | set(now)):
                if key != "out_dir" and base.get(key) != now.get(key):
                    print(f"  基準との違い {key}: {base.get(key)} → {now.get(key)}")
PY
}

# ---- 本体 ------------------------------------------------------------------
{
  for c in "${CONDS[@]}"; do
    echo "[データ作成] $c 開始: $(date '+%F %T')"
    COND=$c bash "$SCRIPTS/run_pipeline.sh" "$SCRIPTS/exps/yolox_tiny_heridal_map_compare.sh"
  done
  check_data "${CONDS[@]}"
  echo "すべて終わりました: $(date '+%F %T')"
} 2>&1 | tee -a "$LOG_DIR/make_data.log"