"""SeaDronesSee Object Detection v2 (SDS-ODv2) のアノテーションを、
mmdet で使う COCO 形式の json に整形する。

visdrone2coco.py と同じ構成・同じ扱いで書いたもの。SDS は配布時点で
COCO 形式なので、VisDrone の txt を読む部分を「公式 json を読む」に置き換えている。

仕様
    - category 0 (ignored) を除外し、5 クラスにする。
      --ignore-mode crowd を指定すると、category 0 を iscrowd=1 として残す
      （COCO 評価で、無視領域内の検出を誤検出として数えなくなる）。
      既定の drop は visdrone2coco.py と同じ扱い。
      ※ SDS の無視領域は画像上で黒塗り済みで、公式 json（Kaggle 版）では
        category 0 のアノテーションは 0 件だった。
    - 公式 json のカテゴリ名が CLASSES と一致するかを確認し、違えば止める。
    - 画像外にはみ出したボックスは画像内に切り詰め、幅か高さが 0 以下に
      なったものは捨てる。
    - 物体 0 個の画像も残す。画像ファイルが無いものだけ除外する。
    - 画像サイズは公式 json の width/height を使う（4K 画像を全部読むと遅いため。
      cv2 で読み直す visdrone2coco.py と違う点）。
    - 画像の付加情報（高度などのメタデータ）は images にそのまま残す。

使い方
    python tools/dataset_converters/seadronessee2coco.py \
        data/SeaDronesSee/annotations/instances_val.json \
        data/SeaDronesSee/images/val \
        data_ann/SeaDronesSee/my_val.json
"""
import argparse
import json
import os
import os.path as osp

CLASSES = ('swimmer', 'boat', 'jetski', 'life_saving_appliances', 'buoy')
# SDS の category 1..5 -> COCO の category_id 1..5（名前は CLASSES 順）
IGNORED_CAT = 0  # 公式 json の 'ignored'（無視領域）の id


def check_categories(categories):
    """公式 json のカテゴリ (id, 名前) が想定（0=ignored, 1..5=CLASSES）と一致するか確かめる"""
    expected = {IGNORED_CAT: 'ignored'}
    expected.update({i + 1: n for i, n in enumerate(CLASSES)})
    actual = {c['id']: c['name'] for c in categories}
    if actual != expected:
        raise ValueError(f'カテゴリが想定と違います: {actual}')


def convert(ann_file, img_dir, out_file, ignore_mode='drop'):
    """公式 json を読み、無視領域の扱い・ボックスの切り詰めを行って out_file に保存する"""
    with open(ann_file) as f:
        src = json.load(f)
    check_categories(src['categories'])

    stats = dict(skipped_cat0=0, skipped_degenerate=0,
                 clipped=0, missing_img=0, crowd=0)

    # --- 画像: ファイルが存在するものだけ残す ---
    images = []
    for img in src['images']:
        if not osp.exists(osp.join(img_dir, img['file_name'])):
            stats['missing_img'] += 1
            continue
        images.append(img)
    img_size = {img['id']: (img['width'], img['height']) for img in images}

    # --- アノテーション: 無視領域の扱いと、画像内への切り詰め ---
    annotations = []
    ann_id = 1  # id は 1 から振り直す
    for a in src['annotations']:
        if a['image_id'] not in img_size:  # 除外した画像の物体は捨てる
            continue
        w, h = img_size[a['image_id']]
        cat = a['category_id']
        crowd = 0
        if cat == IGNORED_CAT:
            if ignore_mode == 'crowd':
                crowd = 1
            else:
                stats['skipped_cat0'] += 1
                continue

        x, y, bw, bh = a['bbox']
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        if (x1, y1, x2, y2) != (x, y, x + bw, y + bh):
            stats['clipped'] += 1
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            stats['skipped_degenerate'] += 1
            continue
        cw, ch = x2 - x1, y2 - y1
        annotations.append(dict(
            id=ann_id, image_id=a['image_id'],
            # crowd 領域は category_id を 1 にしておく（評価では無視される）
            category_id=cat if crowd == 0 else 1,
            # area は切り詰め後のボックス面積（サイズ区分 small/medium/large の基準）
            bbox=[x1, y1, cw, ch], area=cw * ch,
            iscrowd=crowd, ignore=crowd))
        stats['crowd'] += crowd
        ann_id += 1

    categories = [dict(id=i + 1, name=n) for i, n in enumerate(CLASSES)]
    os.makedirs(osp.dirname(osp.abspath(out_file)), exist_ok=True)
    with open(out_file, 'w') as f:
        json.dump(dict(images=images, annotations=annotations,
                       categories=categories), f)

    normal = [a for a in annotations if a['iscrowd'] == 0]
    small = sum(a['area'] < 32 ** 2 for a in normal)
    skipped = stats['skipped_cat0'] + stats['skipped_degenerate']
    print(f'images:{len(images)} annotations:{len(normal)} skipped:{skipped} '
          f'small_ratio:{small / max(len(normal), 1):.3f}')
    print('detail:', stats)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('ann_file', help='公式の instances_{train,val}.json')
    p.add_argument('img_dir', help='対応する images/{train,val} ディレクトリ')
    p.add_argument('out_file')
    p.add_argument('--ignore-mode', choices=['drop', 'crowd'], default='drop')
    a = p.parse_args()
    convert(a.ann_file, a.img_dir, a.out_file, a.ignore_mode)


if __name__ == '__main__':
    main()