#!/usr/bin/env python3
"""
3層ピラミッドCGP-IP用のフィルタ群定義．
  - 前段 (FRONT_FILTERS): 入力・出力ともに 1ch float32, 値域 [0.0, 1.0]
  - 2値化 (BINARIZE_SPECS): 1ch float32 [0.0, 1.0] -> 1ch uint8 {0, 255}
  - 後段 (BACK_FILTERS): 入力・出力ともに 1ch uint8 {0, 255}
"""

from dataclasses import dataclass
from typing import Any, Callable, List, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class FilterSpec:
    name: str
    arity: int  # 1 or 2
    fn: Callable[..., np.ndarray]
    param_choices: Tuple[Any, ...] = (None,)


# =====================================================================
# 入力画像のチャネル分解と3層ピラミッド構築
# =====================================================================

# 6 inputs
#INPUT_CHANNEL_NAMES = ("R", "G", "B", "Gray", "S", "V")
INPUT_CHANNEL_NAMES = ("H", "S", "V")


def equalize_bgr(bgr_img: np.ndarray) -> np.ndarray:
    """
    カラー画像のヒストグラム平坦化（固定前処理）．
    色相(H)・彩度(S)の崩れを防ぐため，HSV空間で明度(V)チャネルのみを平坦化し，
    ピラミッド縮小時の色相補間エラーを避けるためBGRへ戻して返す．
    """
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v_eq = cv2.equalizeHist(v)
    return cv2.cvtColor(cv2.merge([h, s, v_eq]), cv2.COLOR_HSV2BGR)

# No Equalize, 6 inputs
#def extract_channels(bgr_img: np.ndarray) -> List[np.ndarray]:
#    """BGR画像(uint8)を6枚の1ch float32 [0.0, 1.0] 画像へ分解する．"""
#    b, g, r = cv2.split(bgr_img)
#    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
#    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
#    _, s, v = cv2.split(hsv)
#
#    inv255 = np.float32(1.0 / 255.0)
#    return [
#        r.astype(np.float32) * inv255,
#        g.astype(np.float32) * inv255,
#        b.astype(np.float32) * inv255,
#        gray.astype(np.float32) * inv255,
#        s.astype(np.float32) * inv255,
#        v.astype(np.float32) * inv255,
#    ]

def extract_channels(bgr_img: np.ndarray) -> List[np.ndarray]:
    """BGR画像(uint8)をHSVの3枚の1ch float32 [0.0, 1.0] 画像へ分解する．"""
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # OpenCVのuint8 HSVは H: [0, 179], S: [0, 255], V: [0, 255]
    return [
        h.astype(np.float32) * np.float32(1.0 / 179.0),
        s.astype(np.float32) * np.float32(1.0 / 255.0),
        v.astype(np.float32) * np.float32(1.0 / 255.0),
    ]

def build_pyramid_inputs(
    bgr_img: np.ndarray, num_levels: int = 3
) -> List[List[np.ndarray]]:
    """
    元画像から num_levels 層のピラミッド (1, 1/2, 1/4, ...) を生成し，
    各層ごとにチャネル分解したリストを返す．
    戻り値: pyramid[level][channel_idx] -> float32 (H_l, W_l)
    """
    pyramid: List[List[np.ndarray]] = []
    #cur = bgr_img # No Equalize
    cur = equalize_bgr(bgr_img)
    for lv in range(num_levels):
        if lv > 0:
            h, w = cur.shape[:2]
            cur = cv2.resize(cur, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        pyramid.append(extract_channels(cur))
    return pyramid


# =====================================================================
# 前段（濃淡処理）フィルタ: float32 [0.0, 1.0]
# =====================================================================

def _gauss(x: np.ndarray, k: int) -> np.ndarray:
    return cv2.GaussianBlur(x, (k, k), 0)


def _box(x: np.ndarray, k: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (k, k), normalize=True)


def _median(x: np.ndarray, k: int) -> np.ndarray:
    # OpenCVのmedianBlurはfloat32では k=3, 5 のみ対応
    return cv2.medianBlur(np.ascontiguousarray(x, dtype=np.float32), k)


def _sobel_mag(x: np.ndarray, k: int) -> np.ndarray:
    gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=k)
    gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=k)
    mag = cv2.magnitude(gx, gy)
    scale = 4.0 if k == 3 else 32.0
    return np.clip(mag / scale, 0.0, 1.0)


def _laplacian_abs(x: np.ndarray, k: int) -> np.ndarray:
    lap = np.abs(cv2.Laplacian(x, cv2.CV_32F, ksize=k))
    scale = 4.0 if k == 3 else 24.0
    return np.clip(lap / scale, 0.0, 1.0)


def _local_std(x: np.ndarray, k: int) -> np.ndarray:
    mean = cv2.boxFilter(x, -1, (k, k), normalize=True)
    sq_mean = cv2.boxFilter(x * x, -1, (k, k), normalize=True)
    var = np.maximum(sq_mean - mean * mean, 0.0)
    # [0, 1]分布の標準偏差の上限は0.5のため2倍して[0, 1]へ合わせる
    return np.clip(np.sqrt(var) * 2.0, 0.0, 1.0)


def _tophat(x: np.ndarray, k: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    out = cv2.morphologyEx(x, cv2.MORPH_TOPHAT, kernel)
    return np.clip(out, 0.0, 1.0)


def _blackhat(x: np.ndarray, k: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    out = cv2.morphologyEx(x, cv2.MORPH_BLACKHAT, kernel)
    return np.clip(out, 0.0, 1.0)


def _invert(x: np.ndarray, _: Any) -> np.ndarray:
    return 1.0 - x


def _const_mul(x: np.ndarray, c: float) -> np.ndarray:
    return np.clip(x * np.float32(c), 0.0, 1.0)


def _minmax_norm(x: np.ndarray, _: Any) -> np.ndarray:
    mn = float(x.min())
    mx = float(x.max())
    if mx - mn < 1e-6:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)


def _abs_diff(a: np.ndarray, b: np.ndarray, _: Any) -> np.ndarray:
    return np.abs(a - b)


def _sub_clip(a: np.ndarray, b: np.ndarray, _: Any) -> np.ndarray:
    return np.clip(a - b, 0.0, 1.0)


def _avg(a: np.ndarray, b: np.ndarray, _: Any) -> np.ndarray:
    return (a + b) * np.float32(0.5)


def _mul(a: np.ndarray, b: np.ndarray, _: Any) -> np.ndarray:
    return a * b


def _minimum(a: np.ndarray, b: np.ndarray, _: Any) -> np.ndarray:
    return np.minimum(a, b)


def _maximum(a: np.ndarray, b: np.ndarray, _: Any) -> np.ndarray:
    return np.maximum(a, b)


FRONT_FILTERS: Tuple[FilterSpec, ...] = (
    FilterSpec("gauss", 1, _gauss, (3, 5)),
    FilterSpec("box", 1, _box, (3, 5, 7)),
    FilterSpec("median", 1, _median, (3, 5)),
    FilterSpec("sobel_mag", 1, _sobel_mag, (3, 5)),
    FilterSpec("laplacian_abs", 1, _laplacian_abs, (3, 5)),
    FilterSpec("local_std", 1, _local_std, (3, 5, 7)),
    FilterSpec("tophat", 1, _tophat, (3, 5, 7)),
    FilterSpec("blackhat", 1, _blackhat, (3, 5, 7)),
    FilterSpec("invert", 1, _invert, (None,)),
    FilterSpec("const_mul", 1, _const_mul, (0.5, 1.5, 2.0, 3.0)),
    FilterSpec("minmax_norm", 1, _minmax_norm, (None,)),
    FilterSpec("abs_diff", 2, _abs_diff, (None,)),
    FilterSpec("sub_clip", 2, _sub_clip, (None,)),
    FilterSpec("avg", 2, _avg, (None,)),
    FilterSpec("mul", 2, _mul, (None,)),
    FilterSpec("min", 2, _minimum, (None,)),
    FilterSpec("max", 2, _maximum, (None,)),
)


# =====================================================================
# 2値化処理: float32 [0.0, 1.0] -> uint8 {0, 255}
# =====================================================================

def _bin_fixed(x: np.ndarray, th: float) -> np.ndarray:
    return np.where(x >= th, np.uint8(255), np.uint8(0))


def _bin_otsu(x: np.ndarray, _: Any) -> np.ndarray:
    if float(x.max() - x.min()) < 1e-6:
        return np.zeros(x.shape, dtype=np.uint8)
    u8 = np.clip(x * 255.0, 0.0, 255.0).astype(np.uint8)
    _, out = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return out


def _bin_percentile(x: np.ndarray, q: float) -> np.ndarray:
    if float(x.max() - x.min()) < 1e-6:
        return np.zeros(x.shape, dtype=np.uint8)
    th = float(np.percentile(x, q))
    return np.where(x > th, np.uint8(255), np.uint8(0))


BINARIZE_SPECS: Tuple[FilterSpec, ...] = (
    FilterSpec(
        "fixed",
        1,
        _bin_fixed,
        (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90),
    ),
    FilterSpec("otsu", 1, _bin_otsu, (None,)),
    FilterSpec("percentile", 1, _bin_percentile, (70.0, 80.0, 85.0, 90.0, 95.0, 98.0)),
)


# =====================================================================
# 後段（2値処理）フィルタ: uint8 {0, 255}
# =====================================================================

def _dilate(x: np.ndarray, k: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    return cv2.dilate(x, kernel, iterations=1)


def _erode(x: np.ndarray, k: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    return cv2.erode(x, kernel, iterations=1)


def _morph_open(x: np.ndarray, k: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    return cv2.morphologyEx(x, cv2.MORPH_OPEN, kernel)


def _morph_close(x: np.ndarray, k: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    return cv2.morphologyEx(x, cv2.MORPH_CLOSE, kernel)


def _dilate_h(x: np.ndarray, k: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1))
    return cv2.dilate(x, kernel, iterations=1)


def _dilate_v(x: np.ndarray, k: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k))
    return cv2.dilate(x, kernel, iterations=1)


def _close_h(x: np.ndarray, k: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1))
    return cv2.morphologyEx(x, cv2.MORPH_CLOSE, kernel)


def _close_v(x: np.ndarray, k: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k))
    return cv2.morphologyEx(x, cv2.MORPH_CLOSE, kernel)


def _area_open(x: np.ndarray, min_area: int) -> np.ndarray:
    """面積が min_area (px) 未満の白連結成分を除去する．"""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        x, connectivity=8
    )
    if num_labels <= 1:
        return x.copy()
    keep = stats[1:, cv2.CC_STAT_AREA] >= min_area
    lut = np.zeros(num_labels, dtype=np.uint8)
    lut[1:][keep] = 255
    return lut[labels]


def _fill_holes(x: np.ndarray, _: Any) -> np.ndarray:
    """外輪郭の内部を白(255)で塗りつぶす．"""
    contours, _ = cv2.findContours(x, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(x)
    if contours:
        cv2.drawContours(out, contours, -1, 255, thickness=cv2.FILLED)
    return out


def _bit_not(x: np.ndarray, _: Any) -> np.ndarray:
    return cv2.bitwise_not(x)


def _bit_and(a: np.ndarray, b: np.ndarray, _: Any) -> np.ndarray:
    return cv2.bitwise_and(a, b)


def _bit_or(a: np.ndarray, b: np.ndarray, _: Any) -> np.ndarray:
    return cv2.bitwise_or(a, b)


def _bit_xor(a: np.ndarray, b: np.ndarray, _: Any) -> np.ndarray:
    return cv2.bitwise_xor(a, b)


def _bit_diff(a: np.ndarray, b: np.ndarray, _: Any) -> np.ndarray:
    return cv2.bitwise_and(a, cv2.bitwise_not(b))


BACK_FILTERS: Tuple[FilterSpec, ...] = (
    FilterSpec("dilate", 1, _dilate, (3, 5, 7, 9)),
    FilterSpec("erode", 1, _erode, (3, 5, 7, 9)),
    FilterSpec("open", 1, _morph_open, (3, 5, 7, 9)),
    FilterSpec("close", 1, _morph_close, (3, 5, 7, 9)),
    FilterSpec("dilate_h", 1, _dilate_h, (5, 9, 13)),
    FilterSpec("dilate_v", 1, _dilate_v, (5, 9, 13)),
    FilterSpec("close_h", 1, _close_h, (5, 9, 13)),
    FilterSpec("close_v", 1, _close_v, (5, 9, 13)),
    FilterSpec("area_open", 1, _area_open, (8, 16, 32, 64, 128, 256)),
    FilterSpec("fill_holes", 1, _fill_holes, (None,)),
    FilterSpec("not", 1, _bit_not, (None,)),
    FilterSpec("and", 2, _bit_and, (None,)),
    FilterSpec("or", 2, _bit_or, (None,)),
    FilterSpec("xor", 2, _bit_xor, (None,)),
    FilterSpec("diff", 2, _bit_diff, (None,)),
)
