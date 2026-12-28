# ===========================================================================
# Faster R-CNN R101-FPN / SeaDronesSee ODv2 / 非一様縮小（提案手法④、素の mmdet の環境）
#   ポアソン＋ASAP、拡大率2・縮小率0.5、ボックス変換 mean3、マップは CGP
#
# 置き場所: projects/Edge_poisson_asap/configs/（③の frcnn_r101_sds_uniform.py と同じ場所）
#
# 一様縮小の設定（③）をそのまま使い、データの場所・入力の大きさ・評価方法だけ変える。
# 分類損失の重み 2.0 も③から引き継ぐ。
#
# データは tools/make_deformed_dataset.py で事前に作る。YOLOX 用（800x800 の枠）とは別に、
# ZoomDet の Faster R-CNN と同じ 1333x800 の枠で作り直したものを使う:
#   --box 1333 800 --scale-expand 2.0 --scale-shrink 0.5 --bbox-mode mean --bbox-n-per-side 3
#   --map-method cgp
#   --cgp-genome work_dirs/CGP/20261218_040059_SeaDronesSee_learned_a1.2_cw0_s42/best_val_genome.json
#   （val は --save-mesh 付き）
#
# 入力の大きさ（YOLOX 版からの変更点）:
#   変形後の画像はすでに枠に収まる大きさなので、Resize は「倍率 1（大きさを変えない）」にする。
#   Resize(scale=(1333, 800)) のままだと、縦長の画像など、枠の片方の辺に届いていない画像が
#   拡大されてしまうため（YOLOX 版の 800x800 の正方形の枠では、この問題は起きなかった）。
#   Resize 自体を残すのは、検出結果を元の大きさに戻す処理（rescale）が scale_factor を使うため。
#
# 評価（学習中の val と tools/test.py）は OriginalCoordsCocoMetric で行う:
#   検出結果を元画像の座標に戻し、元の正解（my_val.json）で評価するので、
#   small/medium/large の区分も含めて一様縮小の CocoMetric と同じ基準になる。
#
# 実行（workspace/ で）。評価クラスを読み込むため PYTHONPATH に projects/Edge_poisson_asap を加える。
# 学習は長いので tmux の中で:
#   tmux new -s frcnn_sds_cgp1
#   PYTHONPATH=projects/Edge_poisson_asap:$PYTHONPATH python tools/train.py \
#       projects/Edge_poisson_asap/configs/frcnn_r101_sds_poisson_asap_2-05_cgp1.py \
#       --work-dir work_dirs/frcnn_r101_sds_poisson_asap_2-05_cgp1 \
#       2>&1 | tee work_dirs/frcnn_r101_sds_poisson_asap_2-05_cgp1.log
# ===========================================================================
_base_ = './frcnn_r101_sds_uniform.py'

# 評価クラス OriginalCoordsCocoMetric を登録する（edge_poisson_asap/original_coords_metric.py）
custom_imports = dict(imports=['edge_poisson_asap.original_coords_metric'],
                      allow_failed_imports=False)

# make_deformed_dataset.py の --out-dir の親（1333x800 の枠で作り直したもの。名前は作ったものに合わせる）
data_dir = 'data_ann/SeaDronesSee_poisson_asap_2-05_cgp1_1333x800/'
train_ann = data_dir + 'train/annotations.json'
train_img = data_dir + 'train/images/'
val_ann = data_dir + 'val/annotations.json'    # 画像の読み込み用（変形後の座標の正解）
val_img = data_dir + 'val/images/'
orig_val_ann = 'data_ann/SeaDronesSee/my_val.json'  # 評価用（元画像の座標の正解）

# Resize を倍率 1 にする（変形後の画像の大きさをそのまま使う）
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale_factor=1.0, keep_ratio=True),   # 大きさを変えない
    dict(type='RandomFlip', prob=0.5),                        # 左右反転（③と同じ）
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale_factor=1.0, keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))
]

# _base_ で作ったデータローダーの pipeline は _base_ の変数のままなので、ここで明示的に差し替える
train_dataloader = dict(dataset=dict(ann_file=train_ann, data_prefix=dict(img=train_img),
                                     pipeline=train_pipeline))
val_dataloader = dict(dataset=dict(ann_file=val_ann, data_prefix=dict(img=val_img),
                                   pipeline=test_pipeline))
test_dataloader = val_dataloader
val_evaluator = dict(
    type='OriginalCoordsCocoMetric',
    ann_file=orig_val_ann,                  # 元の正解で評価する（サイズ区分も元のまま）
    mesh_dir=data_dir + 'val/meshes',       # 検出結果を元画像の座標に戻すための逆写像
    metric='bbox')                          # classwise=True は一様縮小の設定から引き継ぐ
test_evaluator = val_evaluator