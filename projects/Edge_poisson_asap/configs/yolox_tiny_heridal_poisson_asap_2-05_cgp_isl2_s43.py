r"""
YOLOX-tiny / HERIDAL / 非一様縮小（ポアソン＋ASAP、拡大率2・縮小率0.5、ボックス変換 mean3、
マップは新しい CGP（島2つ・見落としの減点あり）・シード43の遺伝子）

一様縮小の設定（yolox_tiny_heridal_uniform.py）をそのまま使い、データの場所と評価方法だけ変える。
中身は SDS 版の yolox_tiny_sds_poisson_asap_2-05.py と同じ考え方。

データは tools/make_deformed_dataset.py で事前に作ったもの:
  --scale-expand 2.0 --scale-shrink 0.5 --bbox-mode mean --bbox-n-per-side 3
  （--w-target, --w-asap は付けない。他の 2-05 の条件と同じ既定値＝ASAP ありを使う）
  --map-method cgp
  --cgp-genome work_dirs/CGP/HERIDAL/HERIDAL_learned_a1.2_cw0_b1.5_isl2_t50_s43/best_val_genome.json
  （変更: cgp_s44 の設定から、遺伝子とデータの場所だけを変えた。CGP の学習50枚・選択50枚、シード43、
    見落としの減点 1.5、島2つ）
  （val と test は --save-mesh 付き。train は不要）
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

複数の学習シードで回すときは tools/scripts/run_heridal_seeds.sh を使う。

1回だけの実行（workspace/ で）。評価クラスを読み込むため PYTHONPATH に projects/Edge_poisson_asap を加える。
ログは tee で work_dir の中の train.log にも残す（tee は保存先のフォルダがないと書けないので、
先に mkdir -p で作る）:
  mkdir -p work_dirs/yolox_tiny_heridal_poisson_asap_2-05_cgp_isl2_s43
  PYTHONPATH=projects/Edge_poisson_asap:$PYTHONPATH python tools/train.py \
      projects/Edge_poisson_asap/configs/yolox_tiny_heridal_poisson_asap_2-05_cgp_isl2_s43.py \
      --work-dir work_dirs/yolox_tiny_heridal_poisson_asap_2-05_cgp_isl2_s43 \
      2>&1 | tee work_dirs/yolox_tiny_heridal_poisson_asap_2-05_cgp_isl2_s43/train.log
  （auto_scale_lr は親の config で有効にしてあるので --auto-scale-lr は不要）

拡大率などを変えた実験を足すときは、このファイルを _base_ にして
data_dir 以下（train, val, test の json・画像・mesh_dir）を差し替える
"""
_base_ = './yolox_tiny_heridal_uniform.py'

# 評価クラス OriginalCoordsCocoMetric を登録する（edge_poisson_asap/original_coords_metric.py）
custom_imports = dict(imports=['edge_poisson_asap.original_coords_metric'],
                      allow_failed_imports=False)

# 以下のパスはすべて workspace/ からの相対パス（各データセットで data_root='' にするため）
data_dir = 'data_ann/HERIDAL_poisson_asap_2-05_cgp_isl2_s43/'   # make_deformed_dataset.py の --out-dir の親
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