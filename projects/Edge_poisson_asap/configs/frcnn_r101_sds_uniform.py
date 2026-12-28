# ===========================================================================
# Faster R-CNN R101-FPN / SeaDronesSee ODv2 / 一様縮小（比較対象③、素の mmdet の環境）
#
# 置き場所: projects/Edge_poisson_asap/configs/
#
# 目的: ZoomDet（Faster R-CNN）と同じ検出器・同じ学習条件で、提案手法と比べるための一様縮小。
#       ZoomDet の環境で回す一様縮小（①）と数値が揃うかの確認も兼ねる。
#
# 変更（2026-12-28）: RoI ヘッドの分類損失の重みを 2.0 にした（mmdet 標準は 1.0）。
#   ZoomDet の著者の設定（faster-rcnn_r50_fpn_seadronesee.py）が 2.0 で、前の版ではそろっていなかった。
#   ④はこのファイルを _base_ にしているので、④にも自動で反映される
#
# ZoomDet の環境の設定に合わせたところ:
#   - 検出器: Faster R-CNN、backbone は ResNet-101（ImageNet で学習済みの torchvision の重みから）
#   - 入力の正規化: mean=0, std=255（mmdet 標準の ImageNet の平均・標準偏差ではない）
#   - RoI ヘッドの分類損失の重み: 2.0
#   - 入力: 1333x800 の枠に縦横比を保って縮小（Resize scale=(800, 1333) と同じ）
#   - データ拡張: 左右反転のみ
#   - 学習: 24 エポック（2x）、SGD lr=0.01（バッチ 8 のときの値）、momentum 0.9、weight_decay 1e-4、
#           最初の 500 回で学習率を上げ、16・22 エポック目で 1/10 にする
#   - バッチ: 1GPU x 2枚。auto_scale_lr（基準 8枚）で学習率は 0.01 x 2/8 = 0.0025 になる
#   - 学習データは正解のない画像を除く（filter_empty_gt=True, min_size=32）
#   - 評価時の score_thr=0.0、1枚あたり最大 100 個
#
# 著者の設定と違うところ（意図的。①②も同じ条件にそろえてある）:
#   - データ: 自作の COCO 形式（my_{train,val}.json、5クラス。ignored を除外）
#   - チェックポイント: 2 エポックごと・最新 5 個＋val の mAP が最も高いもの
#   - 評価: classwise=True（クラスごとの AP も出す）
#
# 実行（workspace/ で）。学習は長いので tmux の中で:
#   tmux new -s frcnn_sds_uniform
#   python tools/train.py projects/Edge_poisson_asap/configs/frcnn_r101_sds_uniform.py \
#       --work-dir work_dirs/frcnn_r101_sds_uniform 2>&1 | tee work_dirs/frcnn_r101_sds_uniform.log
#   学習率の自動調整はこの config の auto_scale_lr で有効にしてあるので、--auto-scale-lr は不要
# ===========================================================================
_base_ = '../../../configs/faster_rcnn/faster-rcnn_r101_fpn_2x_coco.py'

# 名前は json のカテゴリ名と一致させる（mmdet は名前から category_id を引く）
classes = ('swimmer', 'boat', 'jetski', 'life_saving_appliances', 'buoy')
metainfo = dict(classes=classes)
img_scale = (1333, 800)   # 縮小の枠 (長辺, 短辺)。非一様縮小のデータ作成時の --box 1333 800 と合わせる

model = dict(
    # ZoomDet と同じ正規化（0〜255 を 0〜1 にするだけ）
    data_preprocessor=dict(
        mean=[0., 0., 0.],
        std=[255., 255., 255.],
        bgr_to_rgb=True,
        pad_size_divisor=32),
    roi_head=dict(
        bbox_head=dict(
            num_classes=len(classes),
            # 変更: 著者の設定に合わせて分類損失の重みを 2.0 にする（mmdet 標準は 1.0）
            loss_cls=dict(loss_weight=2.0))),
    # 評価時の設定を ZoomDet にそろえる（mmdet 標準は score_thr=0.05）
    test_cfg=dict(rcnn=dict(score_thr=0.0, max_per_img=100)))

# --- データ ---------------------------------------------------------------
dataset_type = 'CocoDataset'
data_root = ''   # 以下のパスは workspace/ からの相対パス
train_ann = 'data_ann/SeaDronesSee/my_train.json'
train_img = 'data/SeaDronesSee/images/train/'
val_ann = 'data_ann/SeaDronesSee/my_val.json'
val_img = 'data/SeaDronesSee/images/val/'

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=img_scale, keep_ratio=True),  # 枠に縦横比を保って収める
    dict(type='RandomFlip', prob=0.5),                      # 左右反転
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))
]

# データ読み込みの並列プロセス数（YOLOX の設定と同じ。4K 画像の展開と縮小が重いため）
num_workers = 8

train_dataloader = dict(
    batch_size=2,                       # ZoomDet と同じ 1GPU あたり 2 枚
    num_workers=num_workers,
    persistent_workers=num_workers > 0,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        ann_file=train_ann,
        data_prefix=dict(img=train_img),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),   # ZoomDet と同じ
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        ann_file=val_ann,
        data_prefix=dict(img=val_img),
        pipeline=test_pipeline))
test_dataloader = val_dataloader

val_evaluator = dict(type='CocoMetric', ann_file=val_ann, metric='bbox', classwise=True)
test_evaluator = val_evaluator

# --- 学習スケジュール -----------------------------------------------------
# エポック数・学習率の変え方は _base_ の schedule_2x（ZoomDet と同じ内容）をそのまま使う。
# 評価の間隔だけ ZoomDet と同じ 2 エポックにする
train_cfg = dict(max_epochs=24, val_interval=2)

# ZoomDet と同じ「バッチ 8 で lr=0.01」（mmdet 標準の「バッチ 16 で 0.02」と比は同じ）
optim_wrapper = dict(optimizer=dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0001))

# 学習率の自動調整を config 側で有効にする（--auto-scale-lr の付け忘れ防止）。
# 実際のバッチ（1GPU x 2枚）との比 2/8 が lr に掛かる
auto_scale_lr = dict(enable=True, base_batch_size=8)

# チェックポイント: 2 エポックごと・最新 5 個に加えて、val の mAP が最も高かったものを残す
default_hooks = dict(
    checkpoint=dict(interval=2, max_keep_ckpts=5,
                    save_best='coco/bbox_mAP', rule='greater'))