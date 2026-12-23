# ===========================================================================
# YOLOX-tiny / SeaDronesSee ODv2 / 非一様縮小（ポアソン＋ASAP、拡大率2・縮小率0.5、ボックス変換 mean3）
#
# 一様縮小の設定（yolox_tiny_sds_uniform.py）をそのまま使い、データの場所と評価方法だけ変える。
# 中身は VisDrone 版の yolox_tiny_visdrone_poisson_asap.py と同じで、
# yolox_tiny_visdrone_poisson_asap_mean3_2-05.py のデータの差し替えもここにまとめた
# （SDS には既定の変形データ（2点写像など）がないので、1ファイルにした）。
#
# データは tools/make_deformed_dataset.py で事前に作ったもの:
#   --scale-expand 3.0 --scale-shrink 0.5 --bbox-mode mean --bbox-n-per-side 3 --w-target 1.0 --w-asap 0.0
#   --map-method cgp 
#   --cgp-genome work_dirs/CGP/20261218_040059_SeaDronesSee_learned_a1.2_cw0_s42/best_val_genome.json
#   （val は --save-mesh 付き）
#   画像はすでに枠（800x800）に収まる大きさなので、Resize は何もしない（倍率 1）
#   正解ボックスも変形後の座標に変換済み（annotations.json）
#
# 評価（学習中の val と tools/test.py）は OriginalCoordsCocoMetric で行う:
#   検出結果を元画像の座標に戻し、元の正解（my_val.json）で評価するので、
#   small/medium/large の区分も含めて一様縮小の CocoMetric と同じ基準になる。
#   best の選択もこの値で行われる。
#
# クラス（5クラス）、num_workers=8、学習スケジュールなどは yolox_tiny_sds_uniform.py から引き継ぐ。
#
# 実行（workspace/ で）。評価クラスを読み込むため PYTHONPATH に projects/Edge_poisson_asap を加える:
#   PYTHONPATH=projects/Edge_poisson_asap:$PYTHONPATH python tools/train.py \
#       projects/Edge_poisson_asap/configs/yolox_tiny_sds_poisson_3-05_cgp1.py \
#       --auto-scale-lr --work-dir work_dirs/yolox_tiny_sds_poisson_3-05_cgp1  
#
# 拡大率などを変えた実験を足すときは、このファイルを _base_ にして
# data_dir 以下の4か所（train, val, mesh_dir）を差し替える
# ===========================================================================
_base_ = './yolox_tiny_sds_uniform.py'

# 評価クラス OriginalCoordsCocoMetric を登録する（edge_poisson_asap/original_coords_metric.py）
custom_imports = dict(imports=['edge_poisson_asap.original_coords_metric'],
                      allow_failed_imports=False)

data_dir = 'data_ann/SeaDronesSee_poisson_3-05_cgp1/'   # make_deformed_dataset.py の --out-dir の親
train_ann = data_dir + 'train/annotations.json'
train_img = data_dir + 'train/images/'
val_ann = data_dir + 'val/annotations.json'    # 画像の読み込み用（変形後の座標の正解）
val_img = data_dir + 'val/images/'
orig_val_ann = 'data_ann/SeaDronesSee/my_val.json'  # 評価用（元画像の座標の正解）

train_dataloader = dict(dataset=dict(ann_file=train_ann, data_prefix=dict(img=train_img)))
val_dataloader = dict(dataset=dict(ann_file=val_ann, data_prefix=dict(img=val_img)))
test_dataloader = val_dataloader
val_evaluator = dict(
    type='OriginalCoordsCocoMetric',
    ann_file=orig_val_ann,                  # 元の正解で評価する（サイズ区分も元のまま）
    mesh_dir=data_dir + 'val/meshes',       # 検出結果を元画像の座標に戻すためのノード位置・逆写像
    metric='bbox')                          # classwise=True は一様縮小の設定から引き継ぐ
test_evaluator = val_evaluator