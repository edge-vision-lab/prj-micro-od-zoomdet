r"""
YOLOX-tiny / HERIDAL / 非一様縮小（重み付きポアソン＋4隅外積の制約、拡大率2・縮小率0.5、
ボックス変換 mean3、マップは CGP）

yolox_tiny_heridal_poisson_asap_2-05_cgp1.py（ポアソン＋ASAP・CGP マップ）と同じ作りで、
データの場所だけ変えたもの（変更点は「変更」のコメント）。変形の解き方だけを比べられるよう、
マップ（CGP の遺伝子）・拡大率・縮小率・ボックス変換は cgp1 とそろえてある。
（cgp1 の config を _base_ にしないのは、組み立て済みの dict が data_dir の変更に追従しないため）

データは tools/make_deformed_dataset.py で事前に作ったもの:
  --scale-expand 2.0 --scale-shrink 0.5 --bbox-mode mean --bbox-n-per-side 3
  --map-method cgp 
  --cgp-genome work_dirs/CGP/20261218_042959_HERIDAL_learned_a1.2_cw0_s42/best_val_genome.json
  --solver weighted --constraint cross --w-expand 10      （変更: 追加。重み付きポアソン＋4隅外積の制約）
  （w_shrink=1、種類の違う辺の重み w_mix は縮小側＝パターンA、外積の下限 0.05、窓 16+余白6 は既定値）
  （val と test は --save-mesh 付き。train は不要。CGP なので --map-scale は付けない）
  --img-dir は train/val/test とも ../../data/HERIDAL/JPEGImages
  画像はすでに枠（800x800）に収まる大きさなので、Resize は何もしない（倍率 1）
  正解ボックスも変形後の座標に変換済み（annotations.json）

SDS 版との違い
  - 一様縮小の設定で data_root='data/HERIDAL/' にしているので、変形後のデータ
    （data_ann/ の下）を読む train/val/test の各データセットでは data_root='' に戻す。
    （親の data_root 変数を書き換えても、親で組み立て済みの dict には反映されないため、
      各 dataloader の dataset に直接書く）
  - HERIDAL は test にも正解があるので、test は val で代用せず test の変形データを使う。
    test も元画像の座標に戻して評価するので、test の meshes が必要
  - classwise=False（1クラスなので）と auto_scale_lr（config 内で有効）は親から引き継ぐ

評価（学習中の val と tools/test.py）は OriginalCoordsCocoMetric で行う:
  検出結果を元画像の座標に戻し、元の正解（my_val.json / my_test.json）で評価するので、
  small/medium/large の区分も含めて一様縮小の CocoMetric と同じ基準になる。
  best の選択もこの値で行われる。

実行は tools/scripts/exps/yolox_tiny_heridal_weighted_cross_w10_2-05_cgp1.sh を run_pipeline.sh に渡す。
学習だけ手で動かす場合（workspace/ で）。評価クラスを読み込むため PYTHONPATH に projects/Edge_poisson_asap を加える。
ログは tee で work_dir の中の train.log にも残す（tee は保存先のフォルダがないと書けないので、
先に mkdir -p で作る）:
  mkdir -p work_dirs/yolox_tiny_heridal/weighted_cross_w10_2-05_cgp1
  PYTHONPATH=projects/Edge_poisson_asap:$PYTHONPATH python tools/train.py \
      projects/Edge_poisson_asap/configs/yolox_tiny_heridal_weighted_cross_w10_2-05_cgp1.py \
      --work-dir work_dirs/yolox_tiny_heridal/weighted_cross_w10_2-05_cgp1 \
      2>&1 | tee work_dirs/yolox_tiny_heridal/weighted_cross_w10_2-05_cgp1/train.log
  （auto_scale_lr は親の config で有効にしてあるので --auto-scale-lr は不要）

重みなどを変えた実験を足すときは、このファイルをコピーして data_dir を変える
（exp スクリプトの DATA_WARP と必ずそろえる）
"""
_base_ = './yolox_tiny_heridal_uniform.py'

# 評価クラス OriginalCoordsCocoMetric を登録する（edge_poisson_asap/original_coords_metric.py）
custom_imports = dict(imports=['edge_poisson_asap.original_coords_metric'],
                      allow_failed_imports=False)

# 以下のパスはすべて workspace/ からの相対パス（各データセットで data_root='' にするため）
# 変更: 重み付きポアソン（cross, w_expand=10）で作ったデータセットの場所
data_dir = 'data_ann/HERIDAL_weighted_cross_w10_2-05_cgp1/'   # make_deformed_dataset.py の --out-dir の親
train_ann = data_dir + 'train/annotations.json'
train_img = data_dir + 'train/images/'
val_ann = data_dir + 'val/annotations.json'      # 画像の読み込み用（変形後の座標の正解）
val_img = data_dir + 'val/images/'
test_ann = data_dir + 'test/annotations.json'
test_img = data_dir + 'test/images/'
orig_val_ann = 'data_ann/HERIDAL/my_val.json'    # 評価用（元画像の座標の正解）
orig_test_ann = 'data_ann/HERIDAL/my_test.json'

# data_root='' : 親の 'data/HERIDAL/' を打ち消す（変形データは data_ann/ の下にあるため）
train_dataloader = dict(dataset=dict(
    data_root='', ann_file=train_ann, data_prefix=dict(img=train_img)))
val_dataloader = dict(dataset=dict(
    data_root='', ann_file=val_ann, data_prefix=dict(img=val_img)))
test_dataloader = dict(dataset=dict(
    data_root='', ann_file=test_ann, data_prefix=dict(img=test_img)))

val_evaluator = dict(
    type='OriginalCoordsCocoMetric',
    ann_file=orig_val_ann,                  # 元の正解で評価する（サイズ区分も元のまま）
    mesh_dir=data_dir + 'val/meshes',       # 検出結果を元画像の座標に戻すためのノード位置・逆写像
    metric='bbox')                          # classwise=False は一様縮小の設定から引き継ぐ
test_evaluator = dict(
    type='OriginalCoordsCocoMetric',
    ann_file=orig_test_ann,
    mesh_dir=data_dir + 'test/meshes',      # test も --save-mesh 付きで作っておくこと
    metric='bbox')