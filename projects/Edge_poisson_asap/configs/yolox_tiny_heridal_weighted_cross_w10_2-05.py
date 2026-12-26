r"""
YOLOX-tiny / HERIDAL / 非一様縮小（重み付きポアソン＋4隅外積の制約、拡大率2・縮小率0.5、ボックス変換 mean3）

ポアソン＋ASAP の設定（yolox_tiny_heridal_poisson_2-05.py）を _base_ にして、データの場所だけ変える。
評価方法（OriginalCoordsCocoMetric で元画像の座標に戻して評価）・学習の設定・auto_scale_lr は
すべて親（とその親の yolox_tiny_heridal_uniform.py）から引き継ぐ。

データは tools/make_deformed_dataset.py で事前に作ったもの:
  --scale-expand 2.0 --scale-shrink 0.5 --bbox-mode mean --bbox-n-per-side 3 --map-scale 1.0
  --solver weighted --constraint cross --w-expand 10
  （w_shrink=1、種類の違う辺の重み w_mix は縮小側＝パターンA、外積の下限 0.05、窓 16+余白6 は既定値）
  （val と test は --save-mesh 付き。train は不要）
  --img-dir は train/val/test とも ../../data/HERIDAL/JPEGImages
  ※ --map-scale 1.0（マップを内容サイズで作る）は 12/17 の HERIDAL の結果（元座標 mAP 0.380）と同じ条件。
    12/13 のポアソン＋ASAP（親の config のデータ）はマップを元画像から作っているので、比べるときは注意

親の config との違い
  - data_dir（変形後のデータセットの場所）だけ。親で data_dir から組み立て済みの dict は
    data_dir を書き換えても変わらないので、dataloader と evaluator をここで組み立て直す

実行は tools/scripts/exps/yolox_tiny_heridal_weighted_cross_w10_2-05.sh を run_pipeline.sh に渡す
（データ作成・学習・評価をまとめて行う。tmux の中で実行する）。
学習だけ手で動かす場合（workspace/ で。評価クラスを読み込むため PYTHONPATH に projects/Edge_poisson_asap を加える）:
  mkdir -p work_dirs/yolox_tiny_heridal/weighted_cross_w10_2-05
  PYTHONPATH=projects/Edge_poisson_asap:$PYTHONPATH python tools/train.py \
      projects/Edge_poisson_asap/configs/yolox_tiny_heridal_weighted_cross_w10_2-05.py \
      --work-dir work_dirs/yolox_tiny_heridal/weighted_cross_w10_2-05 \
      2>&1 | tee work_dirs/yolox_tiny_heridal/weighted_cross_w10_2-05/train.log
  （auto_scale_lr は親の config で有効にしてあるので --auto-scale-lr は不要）

w_expand=1000 など重みを変えた実験を足すときは、このファイルをコピーして data_dir を変える
（exp スクリプトの DATA_WARP と必ずそろえる）
"""
_base_ = './yolox_tiny_heridal_poisson_2-05.py'

# 以下のパスはすべて workspace/ からの相対パス（各データセットで data_root='' にするため）
data_dir = 'data_ann/HERIDAL_weighted_cross_w10_2-05/'   # make_deformed_dataset.py の --out-dir の親
train_ann = data_dir + 'train/annotations.json'
train_img = data_dir + 'train/images/'
val_ann = data_dir + 'val/annotations.json'      # 画像の読み込み用（変形後の座標の正解）
val_img = data_dir + 'val/images/'
test_ann = data_dir + 'test/annotations.json'
test_img = data_dir + 'test/images/'
orig_val_ann = 'data_ann/HERIDAL/my_val.json'    # 評価用（元画像の座標の正解）
orig_test_ann = 'data_ann/HERIDAL/my_test.json'

# 親と同じく data_root='' : 一様縮小の設定の 'data/HERIDAL/' を打ち消す（変形データは data_ann/ の下にあるため）
train_dataloader = dict(dataset=dict(
    data_root='', ann_file=train_ann, data_prefix=dict(img=train_img)))
val_dataloader = dict(dataset=dict(
    data_root='', ann_file=val_ann, data_prefix=dict(img=val_img)))
test_dataloader = dict(dataset=dict(
    data_root='', ann_file=test_ann, data_prefix=dict(img=test_img)))

# 評価クラス（OriginalCoordsCocoMetric）と custom_imports は親から引き継ぐ。mesh_dir だけ差し替える
val_evaluator = dict(
    ann_file=orig_val_ann,                  # 元の正解で評価する（サイズ区分も元のまま）
    mesh_dir=data_dir + 'val/meshes')       # 検出結果を元画像の座標に戻すためのノード位置・逆写像
test_evaluator = dict(
    ann_file=orig_test_ann,
    mesh_dir=data_dir + 'test/meshes')      # test も --save-mesh 付きで作っておくこと