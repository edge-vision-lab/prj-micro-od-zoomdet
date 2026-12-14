"""HERIDAL（Zenodo 版 heridal_keras_retinanet_voc、PASCAL VOC 形式）の
アノテーションを、mmdet で使う COCO 形式の json に変換する。

visdrone2coco.py / seadronessee2coco.py と同じ構成・同じ扱いで書いたもの。
VOC の XML を読む部分と、分割リスト（ImageSets/Main/*.txt）で画像を選ぶ
部分が HERIDAL 固有。

仕様
    - 分割は ImageSets/Main/{split}.txt をそのまま使う（train/val/trainval/test）。
      分割リストにない XML・画像は使わない。
    - クラスは person の 1 つ。XML に person 以外の名前があれば止める
      （seadronessee2coco.py のカテゴリ確認と同じ考え方）。
    - 空の XML（<annotation/> だけ）の画像も、物体 0 個の画像として残す
      （空の画像を負例として学習に含める方針のため。学習設定では
      filter_empty_gt=False にすること）。
    - 分割リストにあるのに XML か画像ファイルが無いものは除外して数える。
    - 画像サイズは XML ではなく画像ファイルから読む（空の XML にはサイズが無く、
      論文と解像度の食い違いもあるため）。PIL でヘッダだけ読むので 4K でも速い。
      XML のサイズと食い違った枚数、解像度の内訳も表示する。
    - 座標は XML の値をそのまま使い、x = xmin, w = xmax - xmin とする。
      VOC の決まり（1 始まり）とは違い、HERIDAL の XML は COCO と同じ
      「0 から始まる境界の位置」で書かれている（heridal_check_boxes.py で確認:
      端に接したボックスは xmin/ymin = 0、xmax/ymax = 4000/3000 だけで、
      1 や 3999/2999 は無かった）。
      ※ keras-retinanet（AIR 論文の学習コード）は 4 つとも 1 を引いているので、
        AIR とは 1px だけ扱いが違う。
    - 画像外にはみ出したボックスは画像内に切り詰め、幅か高さが 0 以下に
      なったものは捨てる（visdrone2coco.py と同じ）。
    - difficult / truncated は判定には使わず、付加情報として annotations に残す。
    - 撮影地（ファイル名の 2 番目の部分。例：train_MED_4041 -> MED）を
      images の location に残す（撮影地ごとの集計用）。

使い方（ログは .log に保存）
    python tools/dataset_converters/heridal2coco.py \
        data/HERIDAL/ train \
        data_ann/HERIDAL/my_train.json 2>&1 | tee data_ann/HERIDAL/my_train.log
"""
import argparse
import json
import os
import os.path as osp
import xml.etree.ElementTree as ET
from collections import Counter

from PIL import Image

CLASSES = ('person', )
# HERIDAL の 'person' -> COCO の category_id 1
IMG_EXTS = ('.jpg', '.jpeg', '.png')
EXIF_ORIENTATION = 0x0112  # EXIF の回転情報のタグ番号


def read_split(root, split):
    """ImageSets/Main/{split}.txt から、拡張子なしのファイル名の一覧を読む"""
    path = osp.join(root, 'ImageSets', 'Main', f'{split}.txt')
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def index_images(img_dir):
    """JPEGImages/ の画像を「拡張子なしの名前 -> ファイル名」の辞書にする
    （拡張子の大文字・小文字の違いを吸収するため）"""
    return {osp.splitext(f)[0]: f for f in os.listdir(img_dir)
            if f.lower().endswith(IMG_EXTS)}


def read_image_size(path):
    """画像ファイルのヘッダから (幅, 高さ, EXIF の回転情報) を読む"""
    with Image.open(path) as im:
        w, h = im.size
        orientation = im.getexif().get(EXIF_ORIENTATION, 1)
    return w, h, orientation


def parse_xml(xml_path):
    """VOC の XML から、XML に書かれた画像サイズと物体の一覧を読む。
    空の XML（<annotation/> だけ）なら (None, []) を返す"""
    root = ET.parse(xml_path).getroot()
    size = root.find('size')
    xml_size = None
    if size is not None:
        xml_size = (int(float(size.find('width').text)),
                    int(float(size.find('height').text)))
    objects = []
    for obj in root.findall('object'):
        box = obj.find('bndbox')
        objects.append(dict(
            name=obj.find('name').text.strip(),
            # HERIDAL の座標は COCO と同じ 0 始まりの境界の位置なので、そのまま使う
            xyxy=[float(box.find(k).text)
                  for k in ('xmin', 'ymin', 'xmax', 'ymax')],
            difficult=int(obj.findtext('difficult', '0')),
            truncated=int(obj.findtext('truncated', '0'))))
    return xml_size, objects


def convert(root, split, out_file):
    """分割リストの画像について XML を読み、切り詰めなどを行って out_file に保存する"""
    img_dir = osp.join(root, 'JPEGImages')
    ann_dir = osp.join(root, 'Annotations')
    names = read_split(root, split)
    img_files = index_images(img_dir)

    images, annotations = [], []
    stats = dict(skipped_degenerate=0, clipped=0, missing_img=0,
                 missing_xml=0, empty_img=0, size_mismatch=0,
                 rotated_exif=0, difficult=0)
    resolutions = Counter()  # 実際の解像度の内訳
    ann_id = 1  # id は 1 から振る
    img_id = 0
    for name in names:
        # --- 画像と XML: どちらかが無いものは除外する ---
        xml_path = osp.join(ann_dir, name + '.xml')
        if name not in img_files:
            stats['missing_img'] += 1
            continue
        if not osp.exists(xml_path):
            stats['missing_xml'] += 1
            continue

        # --- 画像サイズ: 画像ファイルから読み、XML と比べる ---
        w, h, orientation = read_image_size(osp.join(img_dir, img_files[name]))
        xml_size, objects = parse_xml(xml_path)
        resolutions[f'{w}x{h}'] += 1
        if xml_size is not None and xml_size != (w, h):
            stats['size_mismatch'] += 1
        if orientation != 1:  # 回転情報付きは読み込み時に縦横が入れ替わり得る
            stats['rotated_exif'] += 1

        img_id += 1
        parts = name.split('_')
        images.append(dict(id=img_id, file_name=img_files[name],
                           height=h, width=w,
                           location=parts[1] if len(parts) > 2 else ''))
        if not objects:
            stats['empty_img'] += 1
            continue

        # --- アノテーション: クラス確認と、画像内への切り詰め ---
        for o in objects:
            if o['name'] not in CLASSES:
                raise ValueError(f'想定外のクラス名 {o["name"]!r}: {xml_path}')
            x, y, xmax, ymax = o['xyxy']
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w, xmax), min(h, ymax)
            if (x1, y1, x2, y2) != (x, y, xmax, ymax):
                stats['clipped'] += 1
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                stats['skipped_degenerate'] += 1
                continue
            cw, ch = x2 - x1, y2 - y1
            annotations.append(dict(
                id=ann_id, image_id=img_id,
                category_id=CLASSES.index(o['name']) + 1,
                # area は切り詰め後のボックス面積（サイズ区分 small/medium/large の基準）
                bbox=[x1, y1, cw, ch], area=cw * ch,
                iscrowd=0, ignore=0,
                difficult=o['difficult'], truncated=o['truncated']))
            stats['difficult'] += o['difficult']
            ann_id += 1

    categories = [dict(id=i + 1, name=n) for i, n in enumerate(CLASSES)]
    os.makedirs(osp.dirname(osp.abspath(out_file)), exist_ok=True)
    with open(out_file, 'w') as f:
        json.dump(dict(images=images, annotations=annotations,
                       categories=categories), f)

    small = sum(a['area'] < 32 ** 2 for a in annotations)
    print(f'split:{split} listed:{len(names)} images:{len(images)} '
          f'annotations:{len(annotations)} '
          f'skipped:{stats["skipped_degenerate"]} '
          f'small_ratio:{small / max(len(annotations), 1):.3f}')
    print('detail:', stats)
    print('resolutions:', dict(resolutions))
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', help='heridal_keras_retinanet_voc ディレクトリ'
                                '（Annotations/ JPEGImages/ ImageSets/ を含む）')
    p.add_argument('split', choices=['train', 'val', 'trainval', 'test'])
    p.add_argument('out_file')
    a = p.parse_args()
    convert(a.root, a.split, a.out_file)


if __name__ == '__main__':
    main()