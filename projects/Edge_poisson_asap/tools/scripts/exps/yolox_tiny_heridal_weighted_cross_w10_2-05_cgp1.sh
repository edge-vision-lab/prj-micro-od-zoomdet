#!/usr/bin/env bash
# =============================================================================
# exp_template.sh : 実験ごとの「手書きする変数」だけを集めたファイル
#
#   yolox_tiny_heridal_poisson_asap_2-05_cgp1.sh をコピーして書き換えたもの。run_pipeline.sh に渡して使う:
#     bash tools/scripts/run_pipeline.sh tools/scripts/exps/yolox_tiny_heridal_weighted_cross_w10_2-05_cgp1.sh
#   ※ 長時間かかるので tmux の中で実行する想定
#   ※ このファイルは run_pipeline.sh から source（読み込み）されるだけで、単体では動かさない
#   ※ パスはすべて workspace/ からの相対パス（run_pipeline.sh は workspace/ に移動してから動く）
#   ※ 事前に clarabel を pip で入れておくこと（--solver weighted の制約の解き直しで使う）
#
#   HERIDAL / 重み付きポアソン＋4隅外積の制約（--constraint cross, w_expand=10）
#   拡大率2・縮小率0.5、ボックス変換 mean3、マップは CGP（cgp1 と同じ遺伝子）
#
# cgp1 からの変更点（「変更」のコメントの所）
#   - CONFIG / TRAIN_DIR / EVAL_DIR / DATA_WARP を weighted_cross_w10_2-05_cgp1 用に変更
#   - GEN_ARGS: --solver weighted --constraint cross --w-expand 10 を追加
#     （マップの作り方 --map-method cgp と遺伝子JSONは cgp1 と同じ。比べたいのは解き方だけなので）
#   - GEN_WORKERS: 1プロセスあたり約1GB になったので 2 -> 12 に増やした
# =============================================================================

# ---- 実験の種類 -------------------------------------------------------------
# uniform : 一様縮小（データ作成と変形後座標での評価を飛ばす）
# warp    : 非一様縮小（DATA_WARP にデータセットを作ってから学習）
MODE="warp"

# ---- 学習・評価で使う設定ファイル（事前に自分で作成）-----------------------
CONFIG="projects/Edge_poisson_asap/configs/yolox_tiny_heridal_weighted_cross_w10_2-05_cgp1.py"   # 変更

# ---- 結果の置き場所 ---------------------------------------------------------
TRAIN_DIR="work_dirs/yolox_tiny_heridal/weighted_cross_w10_2-05_cgp1"        # 学習の結果と train.log（変更）
EVAL_DIR="work_dirs/yolox_tiny_heridal/eval_weighted_cross_w10_2-05_cgp1"    # 評価の結果と eval.log（変更）

# ---- 評価に使うチェックポイント ---------------------------------------------
EPOCH=50
CKPT="${TRAIN_DIR}/epoch_${EPOCH}.pth"

# ---- 元データセット（split ごとに個別指定）----------------------------------
# 作らない split は空文字 "" にする（SeaDronesSee・VisDrone は test の正解がないので空）
IMG_DIR_TRAIN="data/HERIDAL/JPEGImages"
IMG_DIR_VAL="data/HERIDAL/JPEGImages"
IMG_DIR_TEST="data/HERIDAL/JPEGImages"

# ---- 事前に作成した元座標のアノテーション（COCO 形式）----------------------
ANN_TRAIN="data_ann/HERIDAL/my_train.json"
ANN_VAL="data_ann/HERIDAL/my_val.json"
ANN_TEST="data_ann/HERIDAL/my_test.json"

# ---- 非一様縮小したデータセットの出力先（MODE=warp のときのみ使用）---------
# この下に train/ val/ test/ が作られる。CONFIG がここを指しているかを実行前に grep で確認する
DATA_WARP="data_ann/HERIDAL_weighted_cross_w10_2-05_cgp1"   # 変更

# ---- データセット作成時の引数（全 split 共通。--ann/--img-dir/--out-dir/--save-mesh は自動）
#   --map-method cgp / --cgp-genome : マップを CGP の前処理手順で作る（cgp1 と同じ遺伝子）
#                                      （CGP では --map-scale は付けない。付けるとエラーになる）
#   --solver weighted : （変更: 追加）ポアソン＋ASAP ではなく、重み付きポアソン＋制約で変形する
#   --constraint cross: （変更: 追加）4隅の外積 >= 0.05（作成者のコード B と同じ制約。裏返りを防ぐ）
#   --w-expand 10     : （変更: 追加）拡大どうしの辺の重み（縮小どうし・種類の違う辺は既定の 1）
GEN_ARGS=(--scale-expand 2.0 --scale-shrink 0.5
          --bbox-mode mean --bbox-n-per-side 3
          --map-method cgp
          --cgp-genome work_dirs/CGP/20261218_042959_HERIDAL_learned_a1.2_cw0_s42/best_val_genome.json
          --solver weighted --constraint cross --w-expand 10)
# 並列プロセス数。weighted は1プロセスあたり約1GB（変更: 2 -> 12）。
# 研究室PCは nproc=20。学習と test のデータ作成を並行する（PARALLEL_TEST_GEN=1）ので、
# 学習のデータ読み込み用と CGP のマップ作成用に少し CPU を残して 12 にしている
GEN_WORKERS=12
# 逆写像（--save-mesh）を保存する split。評価で元の座標に戻す split だけでよい
MESH_SPLITS="val test"
# 裏返りのあった画像がこの枚数を超えたら学習の前で止める（空なら止めない）
MAX_FOLD_IMAGES=""

# ---- 評価 -------------------------------------------------------------------
# 最終評価に使う split（config の test_dataloader と合わせる。SDS・VisDrone は val、HERIDAL は test）
EVAL_SPLIT="test"
SCORE_THR=0.01
# 学習・評価の追加の --cfg-options（任意）
TRAIN_CFG_OPTS=()
TEST_CFG_OPTS=()

# ---- どの段階を実行するか（空白区切り。途中からやり直すときに使う）----------
#   data     : データセット作成（MODE=warp のみ）
#   train    : 学習
#   eval     : tools/test.py での評価（元の座標）
#   deformed : eval_deformed_orig_sizes.py での評価（変形後の座標。MODE=warp のみ）
STAGES="data train eval deformed"

# 1 にすると、学習中に test のデータセット作成を裏で並行して進める（メモリに余裕がある前提）
PARALLEL_TEST_GEN=1

# 1 にすると、既にできている split のデータセットも作り直す（0 なら既存はスキップ）
FORCE_REGEN=0