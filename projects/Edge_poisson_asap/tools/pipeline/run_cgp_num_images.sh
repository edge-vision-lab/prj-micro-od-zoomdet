#!/usr/bin/env bash
# =====================================================================
# run_cgp_num_images.sh
# CGP の学習・選択に使う画像の枚数を変えて，マップの被覆率（枠の中の白の割合）を比べる実験
#
#   条件  : 学習30・選択15 枚（今までのデータ） / 学習100・選択50 枚
#   シード: 42, 43, 44（CGP の乱数だけを変える．画像の選び方のシードは 42 のまま）
#   測定  : train から，どちらの条件でも CGP に使っていない画像 500 枚（全条件で同じ画像）
#           test はリークを避けるため使わない
#
# 流れ: 1. 100枚条件のデータ作成 → 2. CGP の学習（6回） → 3. 被覆率の測定（6回） → 4. まとめ
# 終わった手順は飛ばすので，途中で止まっても同じコマンドで続きから実行できる
#
# 置き場所: projects/Edge_poisson_asap/tools/pipeline/run_cgp_num_images.sh
# 実行（workspace/ で．tmux の中で動かす）:
#   bash projects/Edge_poisson_asap/tools/pipeline/run_cgp_num_images.sh
# =====================================================================
set -euo pipefail

# --------------------------- 設定 ---------------------------
DATASET=HERIDAL
DATASET_DIR=data/HERIDAL                  # ImageSets/, JPEGImages/, Annotations/ がある所
ANN=data_ann/HERIDAL/my_train.json        # 測定に使う正解（train）
IMG_DIR=data/HERIDAL/JPEGImages
SEEDS="42 43 44"
MEASURE_LIMIT=500                         # 測定に使う画像の枚数

ROOT_30=data_ann/CGP                      # 今までの前処理済みデータ（学習30・選択15）
ROOT_100=data_ann/CGP_n100                # 新しく作る前処理済みデータ（学習100・選択50）
OUT=work_dirs/CGP/heridal_num_images      # この実験の保存先

PROJ=projects/Edge_poisson_asap
export PYTHONPATH="$PROJ:${PYTHONPATH:-}"

# --------------------------- 準備 ---------------------------
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1      # 画面の表示とエラーをすべて run.log にも残す
echo "======================================================================"
echo "開始: $(date '+%Y-%m-%d %H:%M:%S')（コンテナの時刻）"

# 必要なものがあるかを先に確かめる（途中で止まって時間を無駄にしないため）
for f in "$DATASET_DIR/ImageSets/Main/train.txt" "$ANN" "$ROOT_30/$DATASET/meta.json"; do
    [ -f "$f" ] || { echo "見つかりません: $f（スクリプト上部の設定を確認してください）"; exit 1; }
done

# ----------------- 1. 100枚条件のデータ作成 -----------------
# 今までのデータと同じ設定（既定の長辺 800px，倍数 8，シード 42）で，枚数だけを変える．
# 出力先を分けるのは，prepare_data.py が出力先の既存データを消してから作り直すため
if [ ! -f "$ROOT_100/$DATASET/meta.json" ]; then
    echo "--- 1. データ作成（学習100・選択50） ---"
    python -m cgp.prepare_data --datasets "$DATASET" --dataset-dir "$DATASET=$DATASET_DIR" \
        --num-train-images 100 --num-val-images 50 --output-dir "$ROOT_100"
fi
echo "30枚条件の meta.json:";  cat "$ROOT_30/$DATASET/meta.json";  echo
echo "100枚条件の meta.json:"; cat "$ROOT_100/$DATASET/meta.json"; echo

# ------------------ 2. 学習と 3. 被覆率の測定 ------------------
for n in 30 100; do
    if [ "$n" = 30 ]; then root=$ROOT_30; else root=$ROOT_100; fi
    for seed in $SEEDS; do
        dir="$OUT/n${n}_s${seed}"

        # last_genome.json は学習の最後に保存されるので，あれば学習済みとみなす
        if [ ! -f "$dir/last_genome.json" ]; then
            echo "--- 2. CGP の学習: n=$n, seed=$seed（$(date '+%H:%M:%S')） ---"
            python -m cgp.train --datasets "$DATASET" --processed-root "$root" \
                --seed "$seed" --out-dir "$dir"
        fi

        # ヒストグラムは測定の最後に保存されるので，あれば測定済みとみなす
        if [ ! -f "$dir/coverage_train/coverage_hist.png" ]; then
            echo "--- 3. 被覆率の測定: n=$n, seed=$seed（$(date '+%H:%M:%S')） ---"
            # 両方の条件で使った画像を除く（測る画像を全条件で同じにするため）
            python "$PROJ/tools/measure_map_coverage.py" \
                --ann "$ANN" --img-dir "$IMG_DIR" \
                --map-method cgp --cgp-genome "$dir/best_val_genome.json" \
                --exclude-cgp-data "$ROOT_30/$DATASET" "$ROOT_100/$DATASET" \
                --limit "$MEASURE_LIMIT" --out-dir "$dir/coverage_train"
        fi
    done
done

# ------------------------- 4. まとめ -------------------------
# 各条件の coverage.log から，p（マップ全体の白の割合）の行と，被覆率の表の見出し・全体の行を抜き出す
{
    echo "条件（n = CGP の学習画像の枚数, s = シード）ごとの結果: $(date '+%Y-%m-%d %H:%M:%S')"
    for n in 30 100; do
        for seed in $SEEDS; do
            log="$OUT/n${n}_s${seed}/coverage_train/coverage.log"
            echo; echo "[n=$n, seed=$seed]"
            echo "p: $(grep '^平均' "$log" | tail -n 1)"
            grep '^group' "$log" | tail -n 1
            grep '^all' "$log" | tail -n 1
        done
    done
} | tee "$OUT/summary.log"

echo; echo "終了: $(date '+%Y-%m-%d %H:%M:%S')"
echo "まとめ: $OUT/summary.log"