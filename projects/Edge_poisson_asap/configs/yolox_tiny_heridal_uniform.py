"""
YOLOX-tiny / HERIDAL / 一様縮小（比較対象）

実行（workspace/ で）:
  python tools/train.py projects/Edge_poisson_asap/configs/yolox_tiny_heridal_uniform.py \\
      --work-dir work_dirs/yolox_tiny_heridal_uniform
  学習率の自動調整（auto_scale_lr）はこの config の中で有効にしてあるので、
  --auto-scale-lr は付けなくてよい（付けても同じ結果になる。二重にかかることはない）。
  学習率の基準は「8GPU x 8枚 = 64枚」なので、実際のバッチの大きさに合わせて
  学習率を自動で比例させる（1GPU x 8枚なら 1/8 になる）。
  これが無効だと学習率が 8 倍になる（オラクル実験で一度起きた）

yolox_tiny_sds_uniform.py からの変更点（それ以外は同じ）
  - データセット: SeaDronesSee ODv2 -> HERIDAL（Zenodo 版 heridal_keras_retinanet_voc）
      クラス数 5 -> 1（person）
      画像は data/HERIDAL/JPEGImages/ に train/val/test がまとめて入っている
      アノテーションは tools/dataset_converters/heridal2coco.py で作った
      data_ann/HERIDAL/my_{train,val,test}.json
  - data_root を '' から 'data/HERIDAL/' に変更。
      注意: mmengine は data_root と ann_file をつなげて読むので、data_ann/ にある json は
      data_root から見た相対パス（'../../data_ann/...'）で書く。
      一方、評価器（CocoMetric）の ann_file は data_root とつながらないので、
      workspace/ からの相対パス（'data_ann/...'）のまま書く
  - test の正解があるので、test_dataloader / test_evaluator は test（my_test.json）を使う
    （SDS は test の正解が非公開なので val で代用していた）。
    学習中の評価と best の選択は val で行う
  - クラスが 1 つなので classwise を False にした（クラス別の表は全体と同じになるだけ）
  - train だけ filter_empty_gt=False（人がいない画像も背景として学習に使う）。
    val / test は評価用のデータセットなので、もともと画像は外されない
  - auto_scale_lr を config 内で有効にした（コマンドの付け忘れを防ぐため）

mmdet 標準の yolox_tiny_8xb8-300e_coco.py からの変更点（SDS 版・VisDrone 版と共通）
  - クラス数 80 -> 1。COCO で学習済みの重みから開始する
  - 入力: 800x800 の枠に縦横比を保って縮小（Resize）し、32 の倍数へのパディングは
          data_preprocessor が行う（正方形へのパディングはしない）
  - データ拡張: Mosaic, RandomAffine, MixUp, BatchSyncRandomResize（入力サイズのランダム変更）
               を使わない。色の変化（YOLOXHSVRandomAug）と左右反転は残す
  - YOLOXModeSwitchHook を外した（Mosaic を使わないので不要。L1 損失の追加も行わない）
  - 学習スケジュール: 学習済みの重みから 50 エポック。ウォームアップ 3 エポック -> cos 型で下げる
  - チェックポイントは 2 エポックごと・最新 5 個を保持し、val の mAP が最も高いもの（best）も残す
"""
_base_ = '../../../configs/yolox/yolox_tiny_8xb8-300e_coco.py'

# 名前は json のカテゴリ名と一致させる（mmdet は名前から category_id を引く）
classes = ('person',)
metainfo = dict(classes=classes)
img_scale = (800, 800)   # 縮小の枠 (幅, 高さ)。非一様縮小のデータ作成時の --box と合わせる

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

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='YOLOXHSVRandomAug'),                         # 色の変化
    dict(type='RandomFlip', prob=0.5),                      # 左右反転
    dict(type='Resize', scale=img_scale, keep_ratio=True),  # 枠に縦横比を保って収める
    # 縮小後に幅か高さが 1px 未満になった正解は学習から外す
    # keep_empty=True: 正解がすべて外れた画像（もともと人がいない画像を含む）も
    # 背景として学習に残す（filter_empty_gt=False と合わせるため）
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1, 1), keep_empty=True),
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))
]

# データ読み込みの並列プロセス数（/dev/shm は override の shm_size で 2GB に増やしてある前提）。
# 増やしていない（64MB のまま）なら 0 にする（このとき persistent_workers は False になる）
num_workers = 8

train_dataloader = dict(
    batch_size=8,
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
    batch_size=8,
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
    batch_size=8,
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

# 評価指標は未決定（AP / AP50 の報告方法、サイズ区分の扱い）。
# CocoMetric は mAP, mAP_50, mAP_75, mAP_s/m/l をすべてログに出すので、まずは全部残しておき、
# どれを報告するかは後で決める（APs は対象が少ないので参考値扱いの予定）
val_evaluator = dict(type='CocoMetric', ann_file=val_ann_eval, metric='bbox', classwise=False)
test_evaluator = dict(type='CocoMetric', ann_file=test_ann_eval, metric='bbox', classwise=False)

# --- 学習スケジュール -----------------------------------------------------
# SDS 版と同じ。HERIDAL の 1 エポックのイテレーション数・所要時間は、
# 最初のログに出る残り時間（eta）と data_time で確認すること
max_epochs = 50
warmup_epochs = 3         # 最初に学習率を 0 から徐々に上げるエポック数
val_interval = 10         # 何エポックごとに val で評価するか
base_lr = 0.01            # 64枚のバッチでの値。下の auto_scale_lr で実際のバッチに比例させる

# 学習率の自動調整を常に有効にする（--auto-scale-lr の付け忘れ防止）。
# 実際の学習率 = base_lr × (GPU数 × batch_size) / base_batch_size
#            = 0.01 × (1 × 8) / 64 = 0.00125（1GPU・8枚のとき）
# base_batch_size=64 は標準設定（8GPU × 8枚）の値で、上の base_lr もこの前提の値
auto_scale_lr = dict(enable=True, base_batch_size=64)

train_cfg = dict(max_epochs=max_epochs, val_interval=val_interval)
optim_wrapper = dict(optimizer=dict(lr=base_lr))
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
# best_coco_bbox_mAP_epoch_{n}.pth として残す（評価指標が AP50 に決まったら
# save_best='coco/bbox_mAP_50' に変える）
default_hooks = dict(
    checkpoint=dict(interval=2, max_keep_ckpts=5,
                    save_best='coco/bbox_mAP', rule='greater'))
custom_hooks = [
    dict(type='SyncNormHook', priority=48),
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0001,
         update_buffers=True, priority=49),
]