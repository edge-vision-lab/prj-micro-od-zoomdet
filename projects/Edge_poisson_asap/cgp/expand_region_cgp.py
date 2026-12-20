#!/usr/bin/env python3
"""
CGP で求めた前処理手順で，拡大／縮小マップ（0/1）を作る．
edge_poisson_asap/make_expand_region.py の get_expand_region（エッジ処理）の代わりに使う．

  - load_cgp_map_config  : 遺伝子JSON（train.py の best_val_genome.json など）を読み，
                           遺伝子とマップを作る解像度（max_side, size_divisor）をまとめて返す．
                           同じパスはプロセスごとに1回だけ読む（lru_cache）．
  - get_expand_region_cgp: 元画像を遺伝子JSONの解像度へリサイズしてから遺伝子を適用し，
                           0/1 マップ（0=縮小，1=拡大）を返す．

解像度は遺伝子JSONの eval_config（prepare_data.py の meta.json から引き継いだ max_side, size_divisor）
で決まる．CGP のフィルタ（カーネルの大きさなど）は画素単位なので，学習時と同じ解像度で使うため．
リサイズには cgp/prepare_data.py の resize_image をそのまま使い，学習時と補間・丸めをそろえる
（縮小はエリア補間，拡大はバイリニア補間）．

置き場所: projects/Edge_poisson_asap/cgp/expand_region_cgp.py
動作確認（projects/Edge_poisson_asap/ で実行）:
  python -m cgp.expand_region_cgp --genome ../../work_dirs/CGP/<出力先>/best_val_genome.json \
      --image 画像 [画像 ...] [--out-dir 保存先]
  （マップの確認用画像 {名前}_cgp_map.png と，マップの大きさ・拡大領域の割合を表示する）
"""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .cgp import PyramidCGPGenome
from .filters import build_pyramid_inputs
from .prepare_data import resize_image

# 確認用画像の既定の保存先（save_dir を渡さないとき）
DEBUG_DIR = Path(__file__).resolve().parent / "debug_map"


@dataclass(frozen=True)
class CGPMapConfig:
    """遺伝子JSONから読んだ，マップ作成に必要な情報"""
    path: str                  # 遺伝子JSONの絶対パス
    genome: PyramidCGPGenome   # 遺伝子
    max_side: int              # マップを作る画像の長辺(px)．0 ならリサイズせず倍数丸めのみ
    size_divisor: int          # 縦横をこの倍数へ丸める（ピラミッドの層数に合わせて補正済み）
    generation: object         # 遺伝子が得られた世代（ログ用．JSON に無ければ "?"）
    pipeline_text: str         # genome.describe() の結果（ログ用）


def _fix_divisor(size_divisor: int, num_levels: int) -> int:
    """
    ピラミッド縮小の端数ズレを防ぐため，倍数を 2^(num_levels-1) の倍数へ切り上げる
    （infer.py の run_single_image と同じ補正）．
    """
    min_div = 1 << (num_levels - 1)
    divisor = max(size_divisor, min_div)
    if divisor % min_div != 0:
        divisor = ((divisor + min_div - 1) // min_div) * min_div
    return divisor


@lru_cache(maxsize=8)
def _load_cached(abs_path: str) -> CGPMapConfig:
    """遺伝子JSONを読む本体（絶対パスを鍵にプロセスごとに1回だけ読む）"""
    with open(abs_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    genome = PyramidCGPGenome.from_dict(data["genome"])
    cfg = data.get("eval_config") or {}

    # 解像度が記録されていない遺伝子JSONは，学習時の解像度が分からないので止める
    # （既定値 800 で黙って進めると，学習時と違う解像度で使ってしまうおそれがある）
    if "max_side" not in cfg or "size_divisor" not in cfg:
        raise ValueError(
            f"遺伝子JSONに max_side / size_divisor がありません: {abs_path}\n"
            "（train.py は前処理済みデータの meta.json から読む．複数データセットで値が違う場合も記録されない）"
        )
    return CGPMapConfig(
        path=abs_path,
        genome=genome,
        max_side=int(cfg["max_side"]),
        size_divisor=_fix_divisor(int(cfg["size_divisor"]), genome.num_levels),
        generation=data.get("generation", "?"),
        pipeline_text=genome.describe(),
    )


def load_cgp_map_config(genome_json) -> CGPMapConfig:
    """遺伝子JSONを読む（相対パスでも同じファイルなら同じキャッシュを使うよう絶対パスに直す）"""
    return _load_cached(os.path.abspath(str(genome_json)))


def describe_cgp_map(genome_json) -> str:
    """ログ用に，遺伝子JSONの場所・世代・解像度・処理手順を文字列にする"""
    c = load_cgp_map_config(genome_json)
    return (
        f"CGP遺伝子: {c.path} (gen={c.generation})\n"
        f"マップを作る画像: 長辺 {c.max_side}px, 縦横は {c.size_divisor} の倍数（遺伝子JSONの設定）\n"
        f"{c.pipeline_text}"
    )


def save_cgp_map_panel(path, img_small: np.ndarray, region_map: np.ndarray) -> None:
    """
    確認用に，[CGP に入れた画像 | マップ（白=拡大） | 重ね合わせ（緑=拡大）] を横に並べて保存する
    （infer.py の run_single_image と同じ並べ方）．
    """
    pred = (region_map > 0).astype(np.uint8) * 255
    overlay = img_small.copy()
    overlay[pred > 0] = (0, 255, 0)
    blended = cv2.addWeighted(overlay, 0.45, img_small, 0.55, 0)
    mid = cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR)
    sep = np.full((img_small.shape[0], 4, 3), 80, dtype=np.uint8)
    cv2.imwrite(str(path), np.hstack([img_small, sep, mid, sep, blended]))


def get_expand_region_cgp(
    img: np.ndarray,
    genome_json,
    name: Optional[str] = None,
    show_img: bool = False,
    save_dir=None,
) -> np.ndarray:
    """
    CGP の前処理手順で 0/1 マップを作る（get_expand_region の CGP 版）．
    img        : 元画像（BGR, uint8）
    genome_json: 遺伝子JSONのパス（train.py の best_val_genome.json など）
    name, show_img, save_dir: show_img=True のとき {save_dir}/{name}_cgp_map.png に確認用画像を保存
                 （save_dir が None なら DEBUG_DIR）
    Returns: 0/1 マップ（uint8．0=縮小，1=拡大）．大きさは遺伝子JSONの解像度（元画像とは違う）
    """
    c = load_cgp_map_config(genome_json)
    # 学習時と同じ解像度・補間へリサイズ（prepare_data.py の resize_image）
    img_small, _, _ = resize_image(img, max_side=c.max_side, size_divisor=c.size_divisor)
    # 学習時と同じ入力（ヒストグラム平坦化 + HSV の3層ピラミッド）を作って遺伝子を適用
    pyr = build_pyramid_inputs(img_small, num_levels=c.genome.num_levels)
    pred = c.genome.forward(pyr)                    # uint8 {0, 255}
    region_map = (pred > 0).astype(np.uint8)        # 0/1 へ（get_expand_region と同じ形式）

    if show_img:
        out_dir = Path(save_dir) if save_dir is not None else DEBUG_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        save_cgp_map_panel(out_dir / f"{name or 'image'}_cgp_map.png", img_small, region_map)
    return region_map


# =====================================================================
# 動作確認
# =====================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="CGP の前処理手順でマップを作る（動作確認）")
    parser.add_argument("--genome", required=True, help="遺伝子JSON（best_val_genome.json など）")
    parser.add_argument("--image", nargs="+", required=True, help="元画像（複数可）")
    parser.add_argument("--out-dir", default=str(DEBUG_DIR), help="確認用画像の保存先")
    args = parser.parse_args()

    print(describe_cgp_map(args.genome))
    for path in args.image:
        img = cv2.imread(path)
        if img is None:
            print(f"[スキップ] 画像を読めません: {path}")
            continue
        name = os.path.splitext(os.path.basename(path))[0]
        region_map = get_expand_region_cgp(img, args.genome, name, show_img=True,
                                           save_dir=args.out_dir)
        p = np.count_nonzero(region_map) / region_map.size   # 拡大領域の割合
        print(f"[{name}] 元画像 {img.shape[1]}x{img.shape[0]} -> マップ "
              f"{region_map.shape[1]}x{region_map.shape[0]}, 拡大領域の割合 p={p:.3f}")
    print(f"保存先: {args.out_dir}")


if __name__ == "__main__":
    main()