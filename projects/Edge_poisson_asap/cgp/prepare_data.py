#!/usr/bin/env python3
"""
マルチデータセット対応の前処理スクリプト (VisDrone2019 / SeaDronesSee / HERIDAL)．
指定した1個以上のデータセットから，各画像を長辺が --max-side (デフォルト 800px) に
なるようリサイズ（800px未満は拡大，ピラミッド用に縦横を --size-divisor の倍数へ調整）し，
切り出しなしで以下をデータセットごとに生成する:
  <output_dir>/<dataset_name>/
    - meta.json
    - {train,val}/
      - images/    : リサイズ済み画像 (.png)
      - bg_masks/  : 純粋な背景マスク: 背景=255, 物体・無視領域=0 (.png)
      - bboxes.json: 有効BBoxの座標リスト {"<img_name>": [[x, y, w, h], ...]}
      - debug/     : 目視確認用画像 (.png)

【変更（CGPの選択用データを公式 train から作る）】
  SeaDronesSee / HERIDAL の val/ は，これまで公式 val から作っていたが，公式 val（HERIDAL は test）は
  検出器の評価に使うため，CGP の個体選択（train.py の best_val_genome）に使うとデータリークになる．
  そこで公式 train だけを読み込み，CGP の学習用（train/）と選択用（val/）に重ならないよう分ける
  （_split_official_train）．出力のディレクトリ名 train/ val/ はそのまま（train.py を変えないため）で，
  val/ の中身が「公式 train から取った選択用」であることを meta.json の select_source に残す．
  注意: SeaDronesSee は動画のフレームなので，公式 train 内で分けると似たフレームが学習用と選択用の
        両方に入りうる（選択が少し甘くなるだけで，検出器の評価には影響しない）．
  VisDrone2019 はもとから1つのフォルダを乱数で分けているので変更なし．

【変更（置き場所・出力先）】
  - projects/Edge_poisson_asap/cgp/prepare_data.py に置き，projects/Edge_poisson_asap/ で
    `python -m cgp.prepare_data ...` として実行する．
  - 既定の出力先を <workspace>/data_ann/CGP にした（このファイルの場所から求める）．
  - --dataset-dir NAME=PATH で，データセットごとの場所を個別に指定できるようにした
    （指定しなければ これまでどおり <data-root>/<dataset名>）．

【変更（画像の選び方: --sampling）】
  - 画像の選び方を --sampling で切り替えられるようにした．
      random   : これまでどおり，シャッフルして先頭から取る（既定．以前と同じ画像が選ばれる）
      proportional : クラス・サイズ・撮影場所などの割合を，公式 train 全体に合わせて選ぶ（今回の変更で追加）
      balanced : 物体のクラスとサイズが満遍なく入るように選ぶ
      （proportional と balanced の中身は balanced_sampling.py）
  - サイズは，最終評価の AP_s / AP_m / AP_l と同じく，元画像での大きさ（COCO の区分）で分ける．
  - proportional と balanced は SeaDronesSee と HERIDAL だけに対応（VisDrone2019 は未対応なのでエラーにする）．
  - そのため ImageRecord に，物体ごとのクラス名・元画像の大きさ・撮影場所を足した．
  - 選んだ画像の内訳を画面と meta.json（sampling, sampling_summary）に残す．

使い方の例（projects/Edge_poisson_asap/ で実行）:
  python -m cgp.prepare_data --datasets SeaDronesSee HERIDAL \
      --data-root ../../data --num-train-images 30 --num-val-images 15
  公式 train 全体の割合に合わせて選ぶ場合（既存の data_ann/CGP を消さないよう，出力先を分ける）:
  python -m cgp.prepare_data --datasets SeaDronesSee HERIDAL --data-root ../../data \
      --sampling proportional --num-train-images 30 --num-val-images 50 \
      --output-dir ../../data_ann/CGP_proportional
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import shutil
from typing import Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import cv2
import numpy as np

# 変更: クラスとサイズを考えて選ぶ処理（同じパッケージ内）
from .balanced_sampling import (
    SIZE_EDGES,
    ImageItem,
    compute_resized_edges,
    find_missing,
    format_summary,
    select_balanced,
    select_proportional,
    summarize,
)


SUPPORTED_DATASETS: Tuple[str, ...] = ("VisDrone2019", "SeaDronesSee", "HERIDAL")

# 変更: 既定の出力先を workspace からの位置で決める
#   このファイルは <workspace>/projects/Edge_poisson_asap/cgp/prepare_data.py にある前提
#   parents[0]=cgp, [1]=Edge_poisson_asap, [2]=projects, [3]=workspace
WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = WORKSPACE_ROOT / "data_ann" / "CGP"

# 変更: 選択用（val/）を何から作ったかの記録（meta.json の select_source）
SELECT_SOURCE = {
    "VisDrone2019": "single_dir_random_split",   # 1つのフォルダを乱数で分割（従来どおり）
    "SeaDronesSee": "official_train",            # 公式 train を学習用と選択用に分割
    "HERIDAL": "official_train",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

Box = Tuple[int, int, int, int]  # (x, y, w, h)


@dataclass(frozen=True)
class ImageRecord:
    dataset: str
    image_path: Path
    valid_boxes: Tuple[Box, ...]
    ignore_boxes: Tuple[Box, ...]
    # 変更: 以下は --sampling が proportional / balanced のときだけに使う
    valid_labels: Tuple[str, ...] = ()           # valid_boxes と同じ順のクラス名
    image_size: Optional[Tuple[int, int]] = None # 元画像の (幅, 高さ)．分からなければ None
    scene: str = ""                              # 撮影場所・動画の名前（似た画像を避けるため）


# =====================================================================
# データセット別アノテーションパーサー・ローダー
# =====================================================================

def parse_visdrone_annotation(txt_path: Path) -> Tuple[List[Box], List[Box]]:
    """
    VisDroneアノテーション(.txt)をパースする．
    形式: x,y,w,h,score,category,truncation,occlusion
      - score == 1 かつ category in [1..10]: 有効な物体
      - それ以外 (category == 0: ignored, category == 11: others 等): 無視領域
    """
    valid_boxes: List[Box] = []
    ignore_boxes: List[Box] = []

    if not txt_path.exists():
        return valid_boxes, ignore_boxes

    with txt_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip().rstrip(",")
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue

            x, y, w, h = map(int, parts[:4])
            score = int(parts[4])
            category = int(parts[5])

            if w <= 0 or h <= 0:
                continue

            if score == 1 and 1 <= category <= 10:
                valid_boxes.append((x, y, w, h))
            else:
                ignore_boxes.append((x, y, w, h))

    return valid_boxes, ignore_boxes


def load_visdrone_splits(
    dataset_dir: Path,
    num_train: int,
    num_val: int,
    rng: random.Random,
    images_dir: Optional[Path] = None,
    annotations_dir: Optional[Path] = None,
) -> Tuple[List[ImageRecord], List[ImageRecord]]:
    """
    VisDrone2019 (単一ディレクトリ構成) から有効物体を1個以上含む画像を読み込み，
    元画像単位で train / val に分割して返す．
    """
    img_dir = images_dir if images_dir is not None else dataset_dir / "images"
    ann_dir = annotations_dir if annotations_dir is not None else dataset_dir / "annotations"

    if not img_dir.exists():
        raise FileNotFoundError(f"VisDrone画像ディレクトリが見つかりません: {img_dir}")
    if not ann_dir.exists():
        raise FileNotFoundError(f"VisDroneアノテーションディレクトリが見つかりません: {ann_dir}")

    all_images = sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not all_images:
        raise FileNotFoundError(f"画像が見つかりません: {img_dir.resolve()}")

    records: List[ImageRecord] = []
    for img_path in all_images:
        ann_path = ann_dir / f"{img_path.stem}.txt"
        valid_boxes, ignore_boxes = parse_visdrone_annotation(ann_path)
        if not valid_boxes:
            continue
        records.append(
            ImageRecord(
                dataset="VisDrone2019",
                image_path=img_path,
                valid_boxes=tuple(valid_boxes),
                ignore_boxes=tuple(ignore_boxes),
            )
        )

    rng.shuffle(records)
    req_total = num_train + num_val
    if len(records) < req_total:
        print(
            f"[WARN] [VisDrone2019] 有効画像数({len(records)}枚)が指定総数({req_total}枚)より少ないため，"
            "利用可能な範囲で分割します．"
        )

    train_records = records[:num_train]
    val_records = records[num_train : num_train + num_val]
    return train_records, val_records


def _seadronessee_scene(im: Dict) -> str:
    """
    （変更: 追加）COCO JSON の画像情報から，元の動画の名前を返す．
    video（動画名）を優先し，無ければ folder_name，video_id の順に使う．どれも無ければ空文字．
    video と folder_name は，source の中にある場合と，画像情報の直下にある場合の両方を調べる．
    """
    src = im.get("source")
    places = (src, im) if isinstance(src, dict) else (im,)
    for key in ("video", "folder_name"):
        for d in places:
            if d.get(key):
                return str(d[key])
    if im.get("video_id") is not None:
        return f"video{im['video_id']}"
    return ""


def _load_seadronessee_split(dataset_dir: Path, split: str) -> List[ImageRecord]:
    """SeaDronesSeeの公式 split (train / val) のCOCO JSONを読み込む．"""
    ann_path = dataset_dir / "annotations" / f"instances_{split}.json"
    img_dir = dataset_dir / "images" / split

    if not ann_path.exists():
        raise FileNotFoundError(f"SeaDronesSeeアノテーションが見つかりません: {ann_path}")
    if not img_dir.exists():
        raise FileNotFoundError(f"SeaDronesSee画像ディレクトリが見つかりません: {img_dir}")

    with ann_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    cat_names = {int(c["id"]): str(c["name"]) for c in coco.get("categories", [])}  # 変更: クラス名
    valid_map: Dict[int, List[Box]] = {}
    label_map: Dict[int, List[str]] = {}   # 変更: valid_map と同じ順のクラス名
    ignore_map: Dict[int, List[Box]] = {}

    for ann in coco.get("annotations", []):
        bbox = ann.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        x = int(round(float(bbox[0])))
        y = int(round(float(bbox[1])))
        w = int(round(float(bbox[2])))
        h = int(round(float(bbox[3])))
        if w <= 0 or h <= 0:
            continue

        img_id = int(ann["image_id"])
        cat_id = int(ann.get("category_id", 0))
        is_ignore = (
            cat_id == 0
            or int(ann.get("ignore", 0) or 0) == 1
            or int(ann.get("iscrowd", 0) or 0) == 1
        )
        if is_ignore:
            ignore_map.setdefault(img_id, []).append((x, y, w, h))
        else:
            valid_map.setdefault(img_id, []).append((x, y, w, h))
            label_map.setdefault(img_id, []).append(cat_names.get(cat_id, f"id{cat_id}"))

    records: List[ImageRecord] = []
    images_sorted = sorted(coco.get("images", []), key=lambda im: str(im.get("file_name", "")))
    for im in images_sorted:
        img_id = int(im["id"])
        vboxes = valid_map.get(img_id)
        if not vboxes:
            continue
        img_path = img_dir / str(im["file_name"])
        if not img_path.exists():
            continue
        iboxes = ignore_map.get(img_id, [])
        records.append(
            ImageRecord(
                dataset="SeaDronesSee",
                image_path=img_path,
                valid_boxes=tuple(vboxes),
                ignore_boxes=tuple(iboxes),
                # 変更: クラスとサイズを考えて選ぶための情報
                valid_labels=tuple(label_map[img_id]),
                image_size=(
                    (int(im["width"]), int(im["height"]))
                    if im.get("width") and im.get("height") else None
                ),
                scene=_seadronessee_scene(im),
            )
        )

    return records


@dataclass
class BalanceConfig:
    """（変更: 追加）proportional / balanced で選ぶときの設定と，選んだ結果の内訳"""
    mode: str                          # "proportional" または "balanced"
    max_side: int                      # リサイズ後の長辺（リサイズ後に残る物体を調べるため）
    size_divisor: int
    min_box_size: int                  # これ未満の物体は評価に使われないので，個数に数えない
    summary: Optional[Dict] = None     # 選んだ画像の内訳（meta.json に残す）


def _make_image_item(record: ImageRecord, cfg: BalanceConfig) -> Optional[ImageItem]:
    """
    （変更: 追加）選ぶときに使う情報を1枚分作る．サイズ区分には元画像での大きさを使う．
    リサイズ後の大きさは process_split と同じ計算で求め，残る物体の判定と参考表示に使う．
    リサイズ後に min_box_size 以上の物体が1個も無ければ None（process_split でも除かれる画像）．
    """
    size = record.image_size
    if size is None:
        # アノテーションに画像の大きさが無いときだけ，画像を読んで調べる
        img = cv2.imread(str(record.image_path))
        if img is None:
            return None
        size = (img.shape[1], img.shape[0])
    orig_w, orig_h = size
    new_w, new_h = compute_resized_shape(orig_w, orig_h, cfg.max_side, cfg.size_divisor)

    labels: List[str] = []
    sizes: List[float] = []           # 元画像での大きさ
    resized_sizes: List[float] = []   # リサイズ後の大きさ
    for box, label in zip(record.valid_boxes, record.valid_labels):
        scaled = scale_box(box, new_w / float(orig_w), new_h / float(orig_h), new_w, new_h)
        if scaled is None or min(scaled[2], scaled[3]) < cfg.min_box_size:
            continue
        labels.append(label)
        sizes.append(float(np.sqrt(box[2] * box[3])))
        resized_sizes.append(float(np.sqrt(scaled[2] * scaled[3])))
    if not labels:
        return None
    return ImageItem(
        labels=tuple(labels),
        sizes=tuple(sizes),
        resized_sizes=tuple(resized_sizes),
        scene=record.scene,
    )


def _split_balanced(
    train_all: List[ImageRecord],
    num_train: int,
    num_val: int,
    rng: random.Random,
    tag: str,
    cfg: BalanceConfig,
) -> Tuple[List[ImageRecord], List[ImageRecord]]:
    """
    （変更: 追加）クラスとサイズを考えて（cfg.mode の選び方で），学習用と選択用を重ならないよう選ぶ．
    選んだ画像の内訳を画面に出し，cfg.summary に入れる．
    """
    pairs = [(rec, _make_image_item(rec, cfg)) for rec in train_all]
    records = [rec for rec, item in pairs if item is not None]
    items = [item for _, item in pairs if item is not None]
    if not items:
        raise RuntimeError(f"[{tag}] 選べる画像がありません．")
    if len(items) < num_train + num_val:
        print(
            f"[WARN] [{tag}] 選べる画像({len(items)}枚)が指定総数({num_train + num_val}枚)より"
            "少ないため，利用可能な範囲で選びます．"
        )
    if len({it.scene for it in items}) <= 1:
        print(f"[WARN] [{tag}] 撮影場所・動画を区別できないため，似た画像が続けて選ばれる可能性があります．")

    select = select_proportional if cfg.mode == "proportional" else select_balanced
    train_idx, val_idx, class_names = select(items, num_train, num_val, rng)

    resized_edges = compute_resized_edges(items)
    print(
        f"[INFO] [{tag}] {cfg.mode} で選んだ結果 "
        f"(サイズ: 元画像の√(幅×高さ)で {SIZE_EDGES[0]:.0f}px, {SIZE_EDGES[1]:.0f}px で区分 / "
        f"参考の縮小後: {resized_edges[0]:.1f}px, {resized_edges[1]:.1f}px で区分)"
    )
    cfg.summary = {"size_edges_px": list(SIZE_EDGES), "resized_edges_px": resized_edges}
    for key, title, idx in (
        ("all", "公式train全体", range(len(items))),
        ("train", "学習用", train_idx),
        ("val", "選択用", val_idx),
    ):
        part = summarize([items[i] for i in idx], class_names, resized_edges)
        cfg.summary[key] = part
        print(format_summary(title, part))
        missing = find_missing(cfg.summary["all"], part)
        if missing:
            print(f"[WARN] [{tag}] {title}に 1 個も無い区分があります: {', '.join(missing)}")
    return [records[i] for i in train_idx], [records[i] for i in val_idx]


def _split_official_train(
    train_all: List[ImageRecord],
    num_train: int,
    num_val: int,
    rng: random.Random,
    tag: str,
    balance: Optional["BalanceConfig"] = None,
) -> Tuple[List[ImageRecord], List[ImageRecord]]:
    """
    （変更: 追加）公式 train だけを，CGP の学習用と選択用（出力の val/）に重ならないよう分ける．
    公式 val / test は検出器の評価に使うので，CGP では読み込まない（データリーク防止）．
    変更: balance を渡すと，クラスとサイズを考えて選ぶ．渡さなければ従来どおり乱数で選ぶ．
    """
    if balance is not None:
        return _split_balanced(train_all, num_train, num_val, rng, tag, balance)

    rng.shuffle(train_all)
    req_total = num_train + num_val
    if len(train_all) < req_total:
        print(
            f"[WARN] [{tag}] 公式trainの有効画像数({len(train_all)}枚)が指定総数({req_total}枚)より少ないため，"
            "利用可能な範囲で分割します．"
        )
    # 先頭を学習用，その続きを選択用にするので重なりは生じない
    return train_all[:num_train], train_all[num_train : num_train + num_val]


def load_seadronessee_splits(
    dataset_dir: Path,
    num_train: int,
    num_val: int,
    rng: random.Random,
    balance: Optional[BalanceConfig] = None,   # 変更: 渡すとクラスとサイズを考えて選ぶ
) -> Tuple[List[ImageRecord], List[ImageRecord]]:
    """
    変更: 公式 train だけから，CGP の学習用と選択用をサンプリングする．
    （公式 val は検出器の評価に使うため読み込まない．以前は公式 val を選択用にしていた）
    """
    train_all = _load_seadronessee_split(dataset_dir, "train")
    return _split_official_train(train_all, num_train, num_val, rng, "SeaDronesSee", balance)


def parse_voc_xml(
    xml_path: Path,
) -> Tuple[List[Box], List[Box], List[str], Optional[Tuple[int, int]]]:
    """
    Pascal VOC XMLアノテーションをパースする．
      - difficult == 1: ignore_boxes
      - それ以外: valid_boxes
    変更: valid_boxes と同じ順のクラス名と，画像の (幅, 高さ)（無ければ None）も返す．
    """
    valid_boxes: List[Box] = []
    ignore_boxes: List[Box] = []
    valid_labels: List[str] = []
    image_size: Optional[Tuple[int, int]] = None

    if not xml_path.exists():
        return valid_boxes, ignore_boxes, valid_labels, image_size

    root = ET.parse(xml_path).getroot()
    try:
        img_w = int(root.findtext("size/width", "0"))
        img_h = int(root.findtext("size/height", "0"))
        if img_w > 0 and img_h > 0:
            image_size = (img_w, img_h)
    except ValueError:
        pass   # 数値でなければ None のまま（後で画像を読んで調べる）
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        try:
            xmin = int(round(float(bb.findtext("xmin", "0"))))
            ymin = int(round(float(bb.findtext("ymin", "0"))))
            xmax = int(round(float(bb.findtext("xmax", "0"))))
            ymax = int(round(float(bb.findtext("ymax", "0"))))
        except (TypeError, ValueError):
            continue

        w = xmax - xmin
        h = ymax - ymin
        if w <= 0 or h <= 0:
            continue

        diff_text = (obj.findtext("difficult") or "0").strip()
        is_difficult = diff_text == "1"
        if is_difficult:
            ignore_boxes.append((xmin, ymin, w, h))
        else:
            valid_boxes.append((xmin, ymin, w, h))
            valid_labels.append((obj.findtext("name") or "object").strip())

    return valid_boxes, ignore_boxes, valid_labels, image_size


def _heridal_scene(img_id: str) -> str:
    """（変更: 追加）画像名の末尾の番号を除いた部分を撮影場所とみなす（例: train_ABC_0001 -> train_ABC）．"""
    return re.sub(r"[_\-]?\d+$", "", img_id)


def _load_heridal_split(dataset_dir: Path, split: str) -> List[ImageRecord]:
    """HERIDAL (Pascal VOC形式) の公式 split (train / val) から有効物体あり画像を読み込む．"""
    split_txt = dataset_dir / "ImageSets" / "Main" / f"{split}.txt"
    img_dir = dataset_dir / "JPEGImages"
    ann_dir = dataset_dir / "Annotations"

    if not split_txt.exists():
        raise FileNotFoundError(f"HERIDAL分割ファイルが見つかりません: {split_txt}")
    if not img_dir.exists() or not ann_dir.exists():
        raise FileNotFoundError(
            f"HERIDALのJPEGImages/Annotationsが見つかりません: {dataset_dir}"
        )

    image_ids = [
        line.strip().split()[0]
        for line in split_txt.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    records: List[ImageRecord] = []
    for img_id in sorted(image_ids):
        ann_path = ann_dir / f"{img_id}.xml"
        valid_boxes, ignore_boxes, valid_labels, image_size = parse_voc_xml(ann_path)
        if not valid_boxes:
            continue

        img_path = img_dir / f"{img_id}.jpg"
        if not img_path.exists():
            found = None
            for ext in (".JPG", ".jpeg", ".png", ".bmp"):
                cand = img_dir / f"{img_id}{ext}"
                if cand.exists():
                    found = cand
                    break
            if found is None:
                continue
            img_path = found

        records.append(
            ImageRecord(
                dataset="HERIDAL",
                image_path=img_path,
                valid_boxes=tuple(valid_boxes),
                ignore_boxes=tuple(ignore_boxes),
                # 変更: クラスとサイズを考えて選ぶための情報
                valid_labels=tuple(valid_labels),
                image_size=image_size,
                scene=_heridal_scene(img_id),
            )
        )

    return records


def load_heridal_splits(
    dataset_dir: Path,
    num_train: int,
    num_val: int,
    rng: random.Random,
    balance: Optional[BalanceConfig] = None,   # 変更: 渡すとクラスとサイズを考えて選ぶ
) -> Tuple[List[ImageRecord], List[ImageRecord]]:
    """
    変更: 公式 train だけから，CGP の学習用と選択用をサンプリングする．
    （公式 val / test は検出器の学習中の評価・最終評価に使うため読み込まない）
    """
    train_all = _load_heridal_split(dataset_dir, "train")
    return _split_official_train(train_all, num_train, num_val, rng, "HERIDAL", balance)


# =====================================================================
# リサイズ・BBox座標変換・マスク・デバッグ画像生成
# =====================================================================

def _round_to_divisor(val: float, divisor: int) -> int:
    return max(divisor, int(round(val / divisor)) * divisor)


def compute_resized_shape(
    orig_w: int, orig_h: int, max_side: int, size_divisor: int
) -> Tuple[int, int]:
    """
    長辺が max_side になるようにリサイズ先サイズ (new_w, new_h) を計算する．
    - 長辺が max_side 未満の画像も拡大して max_side に合わせる．
    - ピラミッド縮小の端数ズレを防ぐため，縦横とも size_divisor の倍数へ丸める．
    - max_side <= 0 の場合はリサイズせず size_divisor の倍数丸めのみを行う．
    """
    if max_side <= 0:
        return (
            _round_to_divisor(float(orig_w), size_divisor),
            _round_to_divisor(float(orig_h), size_divisor),
        )

    if orig_w >= orig_h:
        new_w = _round_to_divisor(float(max_side), size_divisor)
        scale = new_w / float(orig_w)
        new_h = _round_to_divisor(orig_h * scale, size_divisor)
    else:
        new_h = _round_to_divisor(float(max_side), size_divisor)
        scale = new_h / float(orig_h)
        new_w = _round_to_divisor(orig_w * scale, size_divisor)

    return new_w, new_h


def resize_image(
    img: np.ndarray, max_side: int, size_divisor: int
) -> Tuple[np.ndarray, float, float]:
    """画像をリサイズし，(リサイズ後画像, sx, sy) を返す．"""
    orig_h, orig_w = img.shape[:2]
    new_w, new_h = compute_resized_shape(orig_w, orig_h, max_side, size_divisor)

    if new_w == orig_w and new_h == orig_h:
        return img, 1.0, 1.0

    # 縮小時はエイリアシング低減のため INTER_AREA，拡大時は INTER_LINEAR を使用
    interp = cv2.INTER_AREA if (new_w < orig_w or new_h < orig_h) else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    sx = new_w / float(orig_w)
    sy = new_h / float(orig_h)
    return resized, sx, sy


def scale_box(
    box: Box, sx: float, sy: float, img_w: int, img_h: int
) -> Optional[Box]:
    """元画像座標のBBox (x, y, w, h) をリサイズ後の座標系へ変換・クリッピングする．"""
    bx, by, bw, bh = box
    x1 = max(0, min(img_w, int(round(bx * sx))))
    y1 = max(0, min(img_h, int(round(by * sy))))
    x2 = max(0, min(img_w, int(round((bx + bw) * sx))))
    y2 = max(0, min(img_h, int(round((by + bh) * sy))))

    nw = x2 - x1
    nh = y2 - y1
    if nw <= 0 or nh <= 0:
        return None
    return (x1, y1, nw, nh)


def _mask_out_box(
    bg_mask: np.ndarray, box: Box, sx: float, sy: float, img_w: int, img_h: int
) -> None:
    """縮小で0pxに潰れ得る極小物体も含め，最低1pxは bg_mask = 0 にして背景誤学習を防ぐ．"""
    bx, by, bw, bh = box
    x1 = max(0, min(img_w - 1, int(round(bx * sx))))
    y1 = max(0, min(img_h - 1, int(round(by * sy))))
    x2 = max(x1 + 1, min(img_w, int(round((bx + bw) * sx))))
    y2 = max(y1 + 1, min(img_h, int(round((by + bh) * sy))))
    bg_mask[y1:y2, x1:x2] = 0


def make_debug_image(
    img: np.ndarray,
    valid_boxes: Sequence[Sequence[int]],
    bg_mask: np.ndarray,
) -> np.ndarray:
    """
    確認用画像を生成する．
      - 緑枠: 有効BBox (bboxes.json に保存される対象)
      - 赤半透明: 評価除外領域 (無視領域・min_box_size未満の極小物体)
      - 無着色: 純粋な背景 (FPRの計算対象)
    """
    vis = img.copy()

    obj_mask = np.zeros(bg_mask.shape, dtype=np.uint8)
    for x, y, w, h in valid_boxes:
        obj_mask[y : y + h, x : x + w] = 255

    ignore_only = (bg_mask == 0) & (obj_mask == 0)
    overlay = vis.copy()
    overlay[ignore_only] = (0, 0, 255)  # BGR: Red
    vis = cv2.addWeighted(overlay, 0.4, vis, 0.6, 0)

    for x, y, w, h in valid_boxes:
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 1)

    return vis


def process_split(
    records: Sequence[ImageRecord],
    out_split_dir: Path,
    max_side: int,
    size_divisor: int,
    min_box_size: int,
    clean: bool = True,
) -> Tuple[int, int]:
    if clean and out_split_dir.exists():
        shutil.rmtree(out_split_dir)

    img_out_dir = out_split_dir / "images"
    mask_out_dir = out_split_dir / "bg_masks"
    debug_out_dir = out_split_dir / "debug"
    for d in (img_out_dir, mask_out_dir, debug_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    bboxes_dict: Dict[str, List[List[int]]] = {}
    total_images = 0
    total_objects = 0

    for record in records:
        if not record.valid_boxes:
            continue

        img = cv2.imread(str(record.image_path))
        if img is None:
            print(f"[WARN] 画像を読み込めませんでした: {record.image_path}")
            continue

        resized_img, sx, sy = resize_image(img, max_side, size_divisor)
        new_h, new_w = resized_img.shape[:2]

        # 純粋な背景マスクを白(255)で初期化
        bg_mask = np.full((new_h, new_w), 255, dtype=np.uint8)

        # 無視領域を bg_mask = 0 に塗りつぶす
        for ibox in record.ignore_boxes:
            _mask_out_box(bg_mask, ibox, sx, sy, new_w, new_h)

        # 有効BBoxをリサイズ後座標系へ変換
        scaled_valid_boxes: List[List[int]] = []
        for vbox in record.valid_boxes:
            # 物体領域は純粋な背景ではないため，極小でも bg_mask = 0 にする
            _mask_out_box(bg_mask, vbox, sx, sy, new_w, new_h)
            scaled = scale_box(vbox, sx, sy, new_w, new_h)
            if scaled is None:
                continue
            x, y, w, h = scaled
            if w >= min_box_size and h >= min_box_size:
                scaled_valid_boxes.append([x, y, w, h])

        if not scaled_valid_boxes:
            continue

        out_name = f"{record.dataset}_{record.image_path.stem}.png"
        cv2.imwrite(str(img_out_dir / out_name), resized_img)
        cv2.imwrite(str(mask_out_dir / out_name), bg_mask)

        debug_img = make_debug_image(resized_img, scaled_valid_boxes, bg_mask)
        cv2.imwrite(str(debug_out_dir / out_name), debug_img)

        bboxes_dict[out_name] = scaled_valid_boxes
        total_images += 1
        total_objects += len(scaled_valid_boxes)

    json_path = out_split_dir / "bboxes.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(bboxes_dict, f, indent=2)

    print(
        f"[{out_split_dir.parent.name}/{out_split_dir.name}] "
        f"画像数: {total_images}, 総物体数: {total_objects}, 保存先: {out_split_dir}"
    )
    return total_images, total_objects


def parse_dataset_dirs(items: Optional[Sequence[str]]) -> Dict[str, Path]:
    """
    （変更: 追加）--dataset-dir の "NAME=PATH" の並びを {NAME: Path} にする．
    NAME は SUPPORTED_DATASETS のいずれかでなければエラーにする（打ち間違いで無視されるのを防ぐ）．
    """
    overrides: Dict[str, Path] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--dataset-dir は NAME=PATH の形で指定してください: {item}")
        name, path = item.split("=", 1)
        if name not in SUPPORTED_DATASETS:
            raise ValueError(f"--dataset-dir の名前が未対応です: {name} (対応: {SUPPORTED_DATASETS})")
        overrides[name] = Path(path)
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VisDrone2019 / SeaDronesSee / HERIDAL を長辺指定サイズへリサイズして前処理"
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=list(SUPPORTED_DATASETS),
        choices=SUPPORTED_DATASETS,
        help="前処理するデータセット名 (1個以上指定．デフォルト: 全3データセット)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="各データセットディレクトリが置かれている親ディレクトリ",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        nargs="+",
        default=None,
        metavar="NAME=PATH",
        help="（変更: 追加）データセットごとの場所を個別に指定 (例: HERIDAL=../../data/HERIDAL/heridal_keras_retinanet_voc)．"
             "指定しなければ <data-root>/<dataset名>",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,   # 変更: 既定を <workspace>/data_ann/CGP に
        help="前処理済みデータの出力先ルート (<output-dir>/<dataset>/{train,val} に保存)",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=800,
        help="リサイズ後の長辺サイズ(px)．長辺がこれ未満の画像も拡大する (0でリサイズなし)",
    )
    parser.add_argument(
        "--size-divisor",
        type=int,
        default=8,
        help="ピラミッド縮小の端数ズレを防ぐための縦横サイズ倍数 (3層:4以上, 4層:8以上)",
    )
    parser.add_argument(
        "--num-train-images",
        type=int,
        default=30,
        help="各データセットで学習に使う画像数",
    )
    parser.add_argument(
        "--num-val-images",
        type=int,
        default=15,
        help="各データセットで選択用 (出力の val/) に使う画像数．公式 train から学習用と重ならないよう取る",
    )
    parser.add_argument(
        "--min-box-size",
        type=int,
        default=2,
        help="リサイズ後に有効BBoxとみなす最小の幅・高さ(px)",
    )
    parser.add_argument(
        "--sampling",
        type=str,
        default="random",
        choices=("random", "proportional", "balanced"),
        help="（変更: 追加）画像の選び方．random: 従来どおり乱数 / "
             "proportional: クラスとサイズなどを公式trainの割合に合わせる / balanced: クラスとサイズを満遍なく",
    )
    parser.add_argument("--seed", type=int, default=42, help="乱数シード")
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="既存の出力先ディレクトリを削除せずに上書きする",
    )
    args = parser.parse_args()

    if args.size_divisor < 1:
        raise ValueError("--size-divisor は 1 以上にしてください．")
    if args.max_side < 0:
        raise ValueError("--max-side は 0 以上にしてください．")
    if args.max_side > 0 and args.max_side % args.size_divisor != 0:
        raise ValueError(
            f"--max-side ({args.max_side}) は --size-divisor ({args.size_divisor}) の倍数にしてください．"
        )

    selected_datasets = list(dict.fromkeys(args.datasets))
    # 変更: 対応していないデータセットは，前のデータセットを処理し終える前に止める
    if args.sampling != "random" and "VisDrone2019" in selected_datasets:
        raise ValueError(f"--sampling {args.sampling} は VisDrone2019 に対応していません．--datasets で除いてください．")
    clean = not args.no_clean
    dir_overrides = parse_dataset_dirs(args.dataset_dir)   # 変更: 個別指定された場所

    for ds_name in selected_datasets:
        # 変更: 個別指定があればそれを使い，なければ従来どおり <data-root>/<dataset名>
        ds_dir = dir_overrides.get(ds_name, args.data_root / ds_name)
        if not ds_dir.exists():
            raise FileNotFoundError(
                f"データセットディレクトリが見つかりません: {ds_dir.resolve()}"
            )

        ds_rng = random.Random(f"{args.seed}:{ds_name}")

        print(
            f"\n[INFO] データセット読み込み中: {ds_name} ({ds_dir}) "
            f"[max_side={args.max_side}, divisor={args.size_divisor}, sampling={args.sampling}]"
        )
        # 変更: クラスとサイズを考えて選ぶときの設定（random なら None のままで，選び方は従来と同じ）
        balance = (
            BalanceConfig(args.sampling, args.max_side, args.size_divisor, args.min_box_size)
            if args.sampling != "random" else None
        )
        if ds_name == "VisDrone2019":
            train_records, val_records = load_visdrone_splits(
                ds_dir, args.num_train_images, args.num_val_images, ds_rng
            )
        elif ds_name == "SeaDronesSee":
            train_records, val_records = load_seadronessee_splits(
                ds_dir, args.num_train_images, args.num_val_images, ds_rng, balance
            )
        elif ds_name == "HERIDAL":
            train_records, val_records = load_heridal_splits(
                ds_dir, args.num_train_images, args.num_val_images, ds_rng, balance
            )
        else:
            raise ValueError(f"未対応のデータセットです: {ds_name}")

        ds_out_dir = args.output_dir / ds_name
        n_tr, obj_tr = process_split(
            train_records,
            ds_out_dir / "train",
            max_side=args.max_side,
            size_divisor=args.size_divisor,
            min_box_size=args.min_box_size,
            clean=clean,
        )
        n_va, obj_va = process_split(
            val_records,
            ds_out_dir / "val",
            max_side=args.max_side,
            size_divisor=args.size_divisor,
            min_box_size=args.min_box_size,
            clean=clean,
        )

        meta = {
            "dataset": ds_name,
            "max_side": args.max_side,
            "size_divisor": args.size_divisor,
            "min_box_size": args.min_box_size,
            "seed": args.seed,
            "train_images": n_tr,
            "train_objects": obj_tr,
            "val_images": n_va,
            "val_objects": obj_va,
            # 変更: 選択用 (val/) を何から作ったか．official_train なら公式 val / test は未使用
            "select_source": SELECT_SOURCE[ds_name],
            "dataset_dir": str(ds_dir),
            # 変更: 画像の選び方と，選んだ画像の内訳（random なら None）
            "sampling": args.sampling,
            "sampling_summary": balance.summary if balance is not None else None,
        }
        with (ds_out_dir / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()