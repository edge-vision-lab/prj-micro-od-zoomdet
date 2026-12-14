"""
YOLOX-tiny / HERIDAL / 縮小なし（元の解像度のまま学習・評価する参考実験）

実行（workspace/ で、tmux の中で）:
  tmux new -s heridal_noresize
  python tools/train.py projects/Edge_poisson_asap/configs/yolox_tiny_heridal_noresize.py \
      --work-dir work_dirs/yolox_tiny_heridal_noresize
  学習のログは mmengine が work_dir の下に <日時>/<日時>.log として自動で保存する。
  学習率の自動調整（auto_scale_lr）は config 内で有効にしてあるので --auto-scale-lr は不要。

yolox_tiny_heridal_uniform.py からの変更点（それ以外は同じ）
  - Resize を「枠 800x800 に収める」から「倍率 1.0（大きさを変えない）」に変更（train / test 両方）。
      Resize 自体を消すと scale_factor がメタ情報に入らず、PackDetInputs や
      推論結果を元の座標へ戻す処理で必要になるため、倍率 1.0 の Resize として残す。
      HERIDAL の画像（4000x3000 の想定）は 32 の倍数へのパディングで 4000x3008 になる。
  - batch_size を 8 -> 2 に変更（1 枚あたりの画素数が一様縮小の約 25 倍になり、
      8 枚ではメモリが足りない見込みのため）。
  - 勾配の累積（accumulative_counts=4）を追加し、2 枚 x 4 回 = 8 枚ごとに重みを更新する。
      一様縮小と「1 回の更新に使う枚数（8 枚）」と「学習率」をそろえるため。
  - auto_scale_lr の base_batch_size を 64 -> 16 に変更。
      mmengine の自動調整は累積を考慮せず「GPU数 x batch_size」だけで学習率を決めるので、
      0.01 x (1 x 2) / 16 = 0.00125 となり、一様縮小（0.01 x 8 / 64）と同じ学習率になる。
  - val / test の batch_size を 8 -> 2 に変更（評価時のメモリ対策）。
  - チェックポイント・評価の設定は同じ（val で best を選び、test で最終評価）。

比較するときの注意
  - 1 回の更新に使う枚数と学習率はそろえたが、BatchNorm の統計は 2 枚単位で計算されるため、
    一様縮小（8 枚単位）と完全に同じ条件ではない。
  - EMAHook は重みの更新ではなくイテレーションごとに動くので、EMA の更新回数は一様縮小の 4 倍になる。
  - CocoMetric は正解 json（元の座標）の面積でサイズ区分（APs/m/l）を決めるので、
    サイズ区分の境界は一様縮小・非一様縮小と共通。
"""
_base_ = '../../../configs/yolox/yolox_tiny_8xb8-300e_coco.py'

# 名前は json のカテゴリ名と一致させる（mmdet は名前から category_id を引く）
classes = ('person',)
metainfo = dict(classes=classes)

# COCO で学習済みの YOLOX-tiny（mmdet 3.3.0 の configs/yolox/metafile.yml に載っている重み）
load_from = ('https://download.openmmlab.com/mmdetection/v2.0/yolox/yolox_tiny_8x8_300e_coco/'
             'yolox_tiny_8x8_300e_coco_20211124_171234-b4047906.pth')

model = dict(
    data_preprocessor=dict(
        pad_size_divisor=32,      # バッチ内の画像を 32 の倍数の大きさへパディング
        batch_augments=None),     # BatchSyncRandomResize を使わない
    bbox_head=dict(num_classes=len(classes)))

# --- データ ---------------------------------------------------------------
dataset_type = 'CocoDataset'
data_root = 'data/HERIDAL/'          # 画像の置き場所（workspace/ からの相対パス）
img_prefix = 'JPEGImages/'           # data_root の下の画像フォルダ（train/val/test 共通）

# データセット用の json パス（data_root とつながるので data_root からの相対パスで書く）
train_ann = '../../data_ann/HERIDAL/my_train.json'
val_ann = '../../data_ann/HERIDAL/my_val.json'
test_ann = '../../data_ann/HERIDAL/my_test.json'
# 評価器用の json パス（data_root とつながらないので workspace/ からの相対パスで書く）
val_ann_eval = 'data_ann/HERIDAL/my_val.json'
test_ann_eval = 'data_ann/HERIDAL/my_test.json'

# 縮小しないことを表す Resize。倍率 1.0 で大きさは変わらないが、
# scale_factor（=1.0）がメタ情報に入るので、後段の処理がそのまま動く
no_resize = dict(type='Resize', scale_factor=1.0, keep_ratio=True)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='YOLOXHSVRandomAug'),                         # 色の変化
    dict(type='RandomFlip', prob=0.5),                      # 左右反転
    no_resize,                                              # 縮小しない（倍率 1.0）
    # 幅か高さが 1px 未満の正解は学習から外す（一様縮小と同じ条件。元の解像度ではほぼ該当しない）
    # keep_empty=True: 人がいない画像も背景として学習に残す（filter_empty_gt=False と合わせるため）
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1, 1), keep_empty=True),
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    no_resize,                                              # 縮小しない（倍率 1.0）
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))
]

# データ読み込みの並列プロセス数（/dev/shm は override の shm_size で 2GB に増やしてある前提）。
# 増やしていない（64MB のまま）なら 0 にする（このとき persistent_workers は False になる）
num_workers = 8

train_batch_size = 2      # 1 回に GPU へ載せる枚数（メモリ対策で 8 -> 2）
accum_counts = 4          # 何回分の勾配をためてから重みを更新するか（2 x 4 = 8 枚で更新）
eval_batch_size = 2       # val / test の 1 回あたりの枚数

train_dataloader = dict(
    batch_size=train_batch_size,
    num_workers=num_workers,
    # 並列プロセスをエポックをまたいで使い回す（num_workers=0 のときは False でないとエラー）
    persistent_workers=num_workers > 0,
    dataset=dict(
        _delete_=True,            # 標準設定の MultiImageMixDataset（Mosaic 用）を使わない
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        ann_file=train_ann,
        data_prefix=dict(img=img_prefix),
        # 人がいない画像も外さない（背景の学習に使う）
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=eval_batch_size,
    num_workers=num_workers,
    persistent_workers=num_workers > 0,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        ann_file=val_ann,
        data_prefix=dict(img=img_prefix),
        test_mode=True,
        pipeline=test_pipeline))
# test は val と同じ設定で、json だけ test にする
test_dataloader = dict(
    batch_size=eval_batch_size,
    num_workers=num_workers,
    persistent_workers=num_workers > 0,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        ann_file=test_ann,
        data_prefix=dict(img=img_prefix),
        test_mode=True,
        pipeline=test_pipeline))

# 評価指標は一様縮小と同じ（mAP, mAP_50, mAP_75, mAP_s/m/l をすべてログに残す）
val_evaluator = dict(type='CocoMetric', ann_file=val_ann_eval, metric='bbox', classwise=False)
test_evaluator = dict(type='CocoMetric', ann_file=test_ann_eval, metric='bbox', classwise=False)

# --- 学習スケジュール -----------------------------------------------------
# エポック数・ウォームアップ・cos 型の下げ方は一様縮小と同じ。
# 1 エポックのイテレーション数は一様縮小の 4 倍になる（batch_size が 1/4 のため）
max_epochs = 50
warmup_epochs = 3         # 最初に学習率を 0 から徐々に上げるエポック数
val_interval = 10         # 何エポックごとに val で評価するか
base_lr = 0.01            # 64枚のバッチでの値（標準設定の値。下で実際の学習率に変換される）

# 学習率の自動調整を常に有効にする（--auto-scale-lr の付け忘れ防止）。
# 実際の学習率 = base_lr × (GPU数 × batch_size) / base_batch_size
#            = 0.01 × (1 × 2) / 16 = 0.00125（一様縮小の 1GPU・8枚と同じ値）
# 勾配の累積は自動調整に反映されないので、base_batch_size を 64 / accum_counts = 16 にして合わせる
auto_scale_lr = dict(enable=True, base_batch_size=64 // accum_counts)

train_cfg = dict(max_epochs=max_epochs, val_interval=val_interval)
optim_wrapper = dict(
    optimizer=dict(lr=base_lr),
    accumulative_counts=accum_counts)   # accum_counts 回分の勾配をためてから 1 回更新する
param_scheduler = [
    # 最初の warmup_epochs で学習率を 0 から 2次関数的に上げる（1回ごとに更新）
    dict(type='mmdet.QuadraticWarmupLR', by_epoch=True, begin=0, end=warmup_epochs,
         convert_to_iter_based=True),
    # その後、最後まで cos 型で最大値の 5% まで下げる。
    # T_max を残りのエポック数と同じにすると、ちょうど最後のエポックで最小値に届く
    dict(type='CosineAnnealingLR', eta_min_ratio=0.05,   # 下限 = auto-scale-lr で縮めた後の最大学習率 × 0.05
         begin=warmup_epochs, end=max_epochs, T_max=max_epochs - warmup_epochs,
         by_epoch=True, convert_to_iter_based=True),
]

# チェックポイント: 2 エポックごと・最新 5 個に加えて、val の mAP が最も高かったものを
# best_coco_bbox_mAP_epoch_{n}.pth として残す（一様縮小と同じ）
default_hooks = dict(
    checkpoint=dict(interval=2, max_keep_ckpts=5,
                    save_best='coco/bbox_mAP', rule='greater'))
custom_hooks = [
    dict(type='SyncNormHook', priority=48),
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0001,
         update_buffers=True, priority=49),
]