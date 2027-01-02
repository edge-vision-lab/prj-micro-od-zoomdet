#!/usr/bin/env bash
# ===========================================================================
# マップの比較に使う変形データを、複数の条件まとめて作る（学習はしない。HERIDAL・SeaDronesSee 共用）
#
# 使い方（workspace で）:
#   bash projects/Edge_poisson_asap/tools/scripts/make_map_data.sh <データセット> "<条件 ...>"
#   例) bash .../make_map_data.sh sds "poisson_asap_2-05_map1 poisson_asap_2-05_cgp_s42"
#
# 条件の名前と、マップの作り方の対応は exps/map_compare.sh に書いてある
# できている split は飛ばす。作り直すときは、先頭に FORCE_REGEN=1 を付けて実行する
# 最後に、作ったデータの設定と遺伝子を、基準の条件（下の REF）と突き合わせて表示する
# ログ: work_dirs/<config の頭>/map_data/make_data.log
# ===========================================================================
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo '使い方: bash make_map_data.sh <heridal|sds> "<条件 ...>"' >&2
  exit 1
fi
DATASET=$1
read -r -a CONDS <<< "$2"

# ---- データセットごとに違うもの（REF は設定を比べる基準。作成と確認が済んでいる条件）---------
case $DATASET in
  heridal) CONFIG_HEAD=yolox_tiny_heridal; DATA_HEAD=HERIDAL;      SPLITS="train val test"
           REF=poisson_asap_2-05_cgp_s44 ;;
  sds)     CONFIG_HEAD=yolox_tiny_sds;     DATA_HEAD=SeaDronesSee; SPLITS="train val"
           REF=poisson_asap_2-05_cgp_isl2_s42 ;;
  *) echo "エラー: データセットは heridal か sds にしてください: $DATASET" >&2; exit 1 ;;
esac

SCRIPTS=projects/Edge_poisson_asap/tools/scripts
LOG_DIR=work_dirs/$CONFIG_HEAD/map_data

if [[ ! -f tools/train.py || ! -f $SCRIPTS/run_pipeline.sh ]]; then
  echo "エラー: workspace（tools/train.py がある場所）で実行してください" >&2
  exit 1
fi
# 長い作成の途中で止まらないよう、config が全条件そろっているかを先に調べる
for c in "${CONDS[@]}"; do
  f=projects/Edge_poisson_asap/configs/${CONFIG_HEAD}_$c.py
  [[ -f $f ]] || { echo "エラー: config がありません: $f" >&2; exit 1; }
done
mkdir -p "$LOG_DIR"

# ---- できたデータの確認 -------------------------------------------------------
# 基準と違う設定をすべて表示する（マップと出力先の項目だけが違えば正しい）。遺伝子の取り違えも調べる
check_data() {   # 引数: 条件 ...
  python - "$DATA_HEAD" "$SPLITS" "$REF" "$@" <<'PY'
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
    return Path(f"work_dirs/CGP/{head}/{head}_learned_a1.2_cw0{middle}_s{m[2]}/best_val_genome.json")


head, splits, ref, conds = sys.argv[1], sys.argv[2].split(), sys.argv[3], sys.argv[4:]
for cond in [ref] + [c for c in conds if c != ref]:
    print(f"\n######## {cond} ########")
    genome = expected_genome(cond)
    for split in splits:
        d = Path(f"data_ann/{head}_{cond}/{split}")
        ann, now, base = load(d / "annotations.json"), load(d / "settings.json"), \
            load(Path(f"data_ann/{head}_{ref}/{split}/settings.json"))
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
    DATASET=$DATASET COND=$c bash "$SCRIPTS/run_pipeline.sh" "$SCRIPTS/exps/map_compare.sh"
  done
  check_data "${CONDS[@]}"
  echo "すべて終わりました: $(date '+%F %T')"
} 2>&1 | tee -a "$LOG_DIR/make_data.log"