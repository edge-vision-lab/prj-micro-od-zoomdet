"""HERIDAL の画像サイズの食い違いと、画像外にはみ出すボックスを確認する。

heridal2coco.py と同じ場所（tools/dataset_converters/）に置いて使う
（heridal2coco.py の関数をそのまま読み込むため）。

確認すること
    - 画像サイズ: XML のサイズと実際の画像サイズが違う画像、
      または 4000x3000 でない画像を一覧にする。
    - はみ出し: 画像外にはみ出すボックスを一覧にし、
      「xmin/ymin が負」か「xmax/ymax が画像の幅・高さを超える」かを
      区別して表示する（座標は XML の値そのもの。heridal2coco.py の
      parse_xml が 1 を引かない形に変わったため、xmin=0 ははみ出しに数えない）。
    - 図: 上の画像について、ボックスを描いた縮小画像と、
      各ボックスの周りを元の解像度で切り出した画像を out_dir に保存する
      （plt.show は使えないので画像ファイルで保存）。--no-figures で省略できる。
    - 端の座標: 画像の端から EDGE_RANGE px 以内にあるボックスの辺について、
      XML に書かれた値が端からいくつ離れているかを数える
      （例: 右端なら xmax=4000 は「右:-0」、xmax=3999 は「右:-1」）。
      座標の書き方の決まり（0 始まり/1 始まり、xmax を含むか）の判定に使う。

使い方（ログは .log に保存）
    python tools/dataset_converters/heridal_check_boxes.py \
        data/HERIDAL/ test work_dirs/heridal_check/test \
        2>&1 | tee work_dirs/heridal_check/test.log
"""
import argparse
import os
import os.path as osp
from collections import Counter

import cv2

from heridal2coco import index_images, parse_xml, read_image_size, read_split

EXPECTED_SIZE = (4000, 3000)  # 調査記録で多数だった解像度
PREVIEW_SCALE = 0.25          # 全体図の縮小率（4000x3000 -> 1000x750）
CROP_MARGIN = 150             # 切り出し時にボックスの外側に足す余白 [px]
EDGE_RANGE = 2                # 端の座標として数える範囲（端から何 px 以内か）


def count_edges(objects, w, h, counter, edge_boxes, name):
    """画像の端の近くにあるボックスの辺について、XML の値と端との差を数える。
    counter には「左:+0」（xmin=0）や「右:-1」（xmax=w-1）のような形で数を足し、
    右端・下端に接したボックスは edge_boxes に記録する（表示用）"""
    for i, o in enumerate(objects):
        # parse_xml は XML の値をそのまま返すので、整数に丸めるだけ
        xmin, ymin, xmax, ymax = [int(round(v)) for v in o['xyxy']]
        sides = []
        if xmin <= EDGE_RANGE:
            counter[f'左:+{xmin}'] += 1
        if ymin <= EDGE_RANGE:
            counter[f'上:+{ymin}'] += 1
        if xmax >= w - EDGE_RANGE:
            counter[f'右:-{w - xmax}' if xmax <= w else f'右:+{xmax - w}(超過)'] += 1
            sides.append(f'xmax={xmax}(幅{w})')
        if ymax >= h - EDGE_RANGE:
            counter[f'下:-{h - ymax}' if ymax <= h else f'下:+{ymax - h}(超過)'] += 1
            sides.append(f'ymax={ymax}(高さ{h})')
        if sides:
            edge_boxes.append(f'{name} box{i}: {", ".join(sides)}')


def find_outside(objects, w, h):
    """画像外にはみ出すボックスを探し、はみ出し方の種類を付けて返す"""
    found = []
    for i, o in enumerate(objects):
        x1, y1, x2, y2 = o['xyxy']
        kinds = []
        if x1 < 0 or y1 < 0:
            kinds.append('min<0')
        if x2 > w or y2 > h:
            kinds.append('max>画像サイズ')
        if kinds:
            raw = [int(round(v)) for v in o['xyxy']]  # XML に書かれた値
            found.append((i, raw, kinds))
    return found


def save_figures(img_path, objects, name, out_dir):
    """ボックスを描いた縮小全体図と、ボックスごとの原寸の切り出しを保存する"""
    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    # --- 全体図: 縮小画像に赤枠を描く ---
    preview = cv2.resize(img, None, fx=PREVIEW_SCALE, fy=PREVIEW_SCALE,
                         interpolation=cv2.INTER_AREA)
    for o in objects:
        x1, y1, x2, y2 = [int(v * PREVIEW_SCALE) for v in o['xyxy']]
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.imwrite(osp.join(out_dir, f'{name}_all.jpg'), preview)

    # --- 切り出し: ボックスの周りを原寸で切り出し、人物が枠内にいるか見る ---
    for i, o in enumerate(objects):
        x1, y1, x2, y2 = [int(round(v)) for v in o['xyxy']]
        cx1, cy1 = max(0, x1 - CROP_MARGIN), max(0, y1 - CROP_MARGIN)
        cx2, cy2 = min(w, x2 + CROP_MARGIN), min(h, y2 + CROP_MARGIN)
        if cx2 <= cx1 or cy2 <= cy1:  # ボックスが完全に画像外なら切り出せない
            print(f'    box{i}: 画像の完全に外側（切り出しなし）')
            continue
        crop = img[cy1:cy2, cx1:cx2].copy()
        cv2.rectangle(crop, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1),
                      (0, 0, 255), 1)
        cv2.imwrite(osp.join(out_dir, f'{name}_box{i}.jpg'), crop)


def check(root, split, out_dir, figures=True):
    """分割内の全画像を調べ、気になる画像を表示して図を保存する。
    最後に、端の近くにあるボックスの座標の集計を表示する"""
    img_dir = osp.join(root, 'JPEGImages')
    ann_dir = osp.join(root, 'Annotations')
    img_files = index_images(img_dir)
    os.makedirs(out_dir, exist_ok=True)

    n_flagged = 0
    edge_counter = Counter()  # 端との差ごとのボックスの辺の数
    edge_boxes = []           # 右端・下端に接したボックスの一覧
    for name in read_split(root, split):
        if name not in img_files:
            continue
        img_path = osp.join(img_dir, img_files[name])
        w, h, _ = read_image_size(img_path)
        xml_size, objects = parse_xml(osp.join(ann_dir, name + '.xml'))
        count_edges(objects, w, h, edge_counter, edge_boxes, name)

        # --- 気になる画像か判定: サイズの食い違い / 想定外の解像度 / はみ出し ---
        size_diff = xml_size is not None and xml_size != (w, h)
        odd_res = (w, h) != EXPECTED_SIZE
        outside = find_outside(objects, w, h)
        if not (size_diff or odd_res or outside):
            continue

        n_flagged += 1
        ymax = max((o['xyxy'][3] for o in objects), default=0)
        print(f'{name}: 実際={w}x{h} XML={xml_size} 物体={len(objects)} '
              f'ボックスのymax最大={ymax:.0f}')
        for i, raw, kinds in outside:
            print(f'    box{i}: XML座標(xmin,ymin,xmax,ymax)={raw} -> {", ".join(kinds)}')
        if figures:
            save_figures(img_path, objects, name, out_dir)

    print(f'split:{split} 該当画像:{n_flagged} 図の保存先:{out_dir}')

    # --- 端の座標の集計: 座標の書き方の決まりを判定するための材料 ---
    print('右端・下端に接したボックス:')
    for line in edge_boxes:
        print('    ' + line)
    print(f'端の座標の集計（端から{EDGE_RANGE}px以内）:', dict(sorted(edge_counter.items())))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', help='Annotations/ JPEGImages/ ImageSets/ を含むディレクトリ')
    p.add_argument('split', choices=['train', 'val', 'trainval', 'test'])
    p.add_argument('out_dir', help='確認用の図を保存するディレクトリ')
    p.add_argument('--no-figures', action='store_true',
                   help='図を保存しない（端の座標の集計だけ見たいとき）')
    a = p.parse_args()
    check(a.root, a.split, a.out_dir, figures=not a.no_figures)


if __name__ == '__main__':
    main()