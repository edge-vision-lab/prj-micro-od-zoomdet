#!/usr/bin/env python3
"""
マルチデータセット対応の高速評価モジュール．
cv2.integral を用いて各BBoxの白ピクセル占有率（線形 / ソフトキャップ / ハードキャップ）と，
bg_mask 上での誤検出率 (FPR) から適応度を計算する．

複数データセットが混在する場合は，デフォルト (balance_datasets=True) で
データセットごとに Micro 平均スコアを計算し，それらをデータセット間で等重み平均する．

【変更（パッケージ化）】
  cgp, filters を相対 import（from .cgp / from .filters）に変更した．処理の中身は変更なし．
  動作確認は projects/Edge_poisson_asap/ で `python -m cgp.evaluator` として実行する．

【変更（見落としの減点）】
  適応度に「見落とした物体の割合」の減点を足せるようにした（miss_weight = β）．
    Fitness = mean(s(r)) - alpha * FPR - miss_weight * (r < recall_th の物体の割合)
  既定は 0 で，以前と同じ点数になる．
  理由: 今までの式では，物体を1つ見落としても白を十分減らせば点数が上がるため．
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import warnings

import cv2
import numpy as np

# 変更: 同じパッケージ内のファイルを相対 import する
from .cgp import PyramidCGPGenome
from .filters import build_pyramid_inputs


@dataclass
class SampleData:
    name: str
    pyramid: List[List[np.ndarray]]
    bg_mask: np.ndarray  # uint8 {0, 255}, 純粋な背景のみ 255
    bg_pixels: int
    x1: np.ndarray  # int32, shape (M,)
    y1: np.ndarray  # int32, shape (M,)
    x2: np.ndarray  # int32, shape (M,)
    y2: np.ndarray  # int32, shape (M,)
    areas: np.ndarray  # float32, shape (M,)
    bgr_img: Optional[np.ndarray] = None  # 可視化用 (必要時のみ保持)
    dataset: str = "default"  # 由来データセット名


@dataclass(frozen=True)
class EvalResult:
    fitness: float
    mean_box_score: float  # 線形 / ソフトキャップ / ハードキャップ適用後の枠スコア平均
    mean_raw_fill: float   # 加工前の素の白占有率平均
    fpr: float
    obj_recall: float      # 素の占有率 >= recall_th の物体割合 (miss_weight > 0 なら見落としの減点にも使う)
    num_objects: int


def infer_dataset_name(split_dir: Path) -> str:
    """ディレクトリパスからデータセット名を推定する．"""
    if split_dir.name in ("train", "val", "test"):
        parent_name = split_dir.parent.name
        if parent_name and parent_name not in ("processed", ".", "data"):
            return parent_name
        return "default"
    return split_dir.name or "default"


def resolve_split_dirs(
    processed_root: Path,
    datasets: Optional[Sequence[str]],
    split: str,
    explicit_dirs: Optional[Sequence[Path]],
    default_dir: Optional[Path] = None,
) -> List[Tuple[str, Path]]:
    """
    --datasets 指定または明示的ディレクトリ指定から (dataset_name, split_dir) の一覧を解決する．
    """
    if datasets:
        unique_ds = list(dict.fromkeys(datasets))
        return [(ds, processed_root / ds / split) for ds in unique_ds]

    dirs = list(explicit_dirs) if explicit_dirs else ([default_dir] if default_dir is not None else [])
    resolved: List[Tuple[str, Path]] = []
    used_names: Dict[str, int] = {}
    for d in dirs:
        base_name = infer_dataset_name(d)
        cnt = used_names.get(base_name, 0)
        used_names[base_name] = cnt + 1
        name = base_name if cnt == 0 else f"{base_name}_{cnt}"
        resolved.append((name, d))
    return resolved


def load_dataset(
    split_dir: Path,
    num_levels: int = 3,
    max_samples: Optional[int] = None,
    keep_bgr: bool = False,
    dataset_name: Optional[str] = None,
) -> List[SampleData]:
    """
    prepare_data.py が生成した単一ディレクトリ (train または val) を読み込み，
    ピラミッド入力と評価用配列を事前構築して返す．
    """
    bboxes_path = split_dir / "bboxes.json"
    img_dir = split_dir / "images"
    mask_dir = split_dir / "bg_masks"

    if not bboxes_path.exists():
        raise FileNotFoundError(f"bboxes.json が見つかりません: {bboxes_path}")

    with bboxes_path.open("r", encoding="utf-8") as f:
        bboxes_dict = json.load(f)

    names = sorted(bboxes_dict.keys())
    if max_samples is not None:
        names = names[:max_samples]

    ds_label = dataset_name if dataset_name is not None else infer_dataset_name(split_dir)

    samples: List[SampleData] = []
    for name in names:
        img_path = img_dir / name
        mask_path = mask_dir / name

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        bg_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if bgr is None or bg_mask is None:
            print(f"[WARN] 読み込みをスキップしました: {name}")
            continue

        h, w = bgr.shape[:2]
        _, bg_mask = cv2.threshold(bg_mask, 127, 255, cv2.THRESH_BINARY)
        bg_pixels = int(cv2.countNonZero(bg_mask))

        raw_boxes = bboxes_dict[name]
        x1_list, y1_list, x2_list, y2_list = [], [], [], []
        for bx, by, bw, bh in raw_boxes:
            cx1 = max(0, min(w, int(bx)))
            cy1 = max(0, min(h, int(by)))
            cx2 = max(0, min(w, int(bx + bw)))
            cy2 = max(0, min(h, int(by + bh)))
            if cx2 > cx1 and cy2 > cy1:
                x1_list.append(cx1)
                y1_list.append(cy1)
                x2_list.append(cx2)
                y2_list.append(cy2)

        x1 = np.asarray(x1_list, dtype=np.int32)
        y1 = np.asarray(y1_list, dtype=np.int32)
        x2 = np.asarray(x2_list, dtype=np.int32)
        y2 = np.asarray(y2_list, dtype=np.int32)
        areas = ((x2 - x1) * (y2 - y1)).astype(np.float32)

        pyramid = build_pyramid_inputs(bgr, num_levels=num_levels)

        samples.append(
            SampleData(
                name=name,
                pyramid=pyramid,
                bg_mask=bg_mask,
                bg_pixels=bg_pixels,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                areas=areas,
                bgr_img=bgr if keep_bgr else None,
                dataset=ds_label,
            )
        )

    if not samples:
        raise RuntimeError(f"有効なサンプルが読み込めませんでした: {split_dir}")

    return samples


def load_datasets(
    dataset_dirs: Sequence[Tuple[str, Path]],
    num_levels: int = 3,
    max_samples: Optional[int] = None,
    max_samples_per_dataset: Optional[int] = None,
    keep_bgr: bool = False,
) -> List[SampleData]:
    """
    1個以上の (dataset_name, split_dir) を読み込み結合して返す．
    - max_samples_per_dataset: 各データセットごとの上限
    - max_samples: 全体上限（複数データセット時は均等配分して偏りを防ぐ）
    """
    if not dataset_dirs:
        raise ValueError("読み込むデータセットディレクトリが指定されていません．")

    n_ds = len(dataset_dirs)
    per_ds_limits: List[Optional[int]] = [max_samples_per_dataset] * n_ds

    if max_samples is not None:
        base = max_samples // n_ds
        rem = max_samples % n_ds
        for i in range(n_ds):
            quota = base + (1 if i < rem else 0)
            if per_ds_limits[i] is None:
                per_ds_limits[i] = quota
            else:
                per_ds_limits[i] = min(per_ds_limits[i], quota)

    all_samples: List[SampleData] = []
    for (ds_name, split_dir), limit in zip(dataset_dirs, per_ds_limits):
        if limit is not None and limit <= 0:
            continue
        ds_samples = load_dataset(
            split_dir,
            num_levels=num_levels,
            max_samples=limit,
            keep_bgr=keep_bgr,
            dataset_name=ds_name,
        )
        all_samples.extend(ds_samples)

    if not all_samples:
        raise RuntimeError(f"有効なサンプルが読み込めませんでした: {dataset_dirs}")

    return all_samples


class DatasetEvaluator:
    """
    各BBoxの白占有率スコアと背景FPRから適応度を計算する評価クラス:
      s(r) = cap_weight * min(r / cap_ratio, 1.0) + (1 - cap_weight) * r
      Fitness = mean_i(s(r_i)) - alpha * FPR - miss_weight * (r_i < recall_th の物体の割合)

    集計モード:
      - balance_datasets=True (デフォルト):
          複数データセットがあるとき，各データセットごとにMicro平均を算出し，
          それらをデータセット間で等重み平均する（単一データセット時は従来Micro平均と一致）．
      - balance_datasets=False:
          全データセットの全物体・全背景を合算したMicro平均を算出する．

    キャップモード切替:
      - cap_weight == 0.0: 線形 (min_safe_alpha = 1.0)
      - 0.0 < cap_weight < 1.0: ソフトキャップ
      - cap_weight == 1.0: ハードキャップ
    """

    def __init__(
        self,
        samples: Sequence[SampleData],
        alpha: float = 1.2,
        cap_ratio: float = 0.5,
        cap_weight: float = 0.0,
        recall_th: float = 0.2,
        strict_noise_check: bool = True,
        balance_datasets: bool = True,
        miss_weight: float = 0.0,   # 変更: 見落としの減点の重み（β）
    ):
        if cap_ratio <= 0.0 or cap_ratio > 1.0:
            raise ValueError("cap_ratio は (0.0, 1.0] の範囲で指定してください．")
        if cap_weight < 0.0 or cap_weight > 1.0:
            raise ValueError("cap_weight は [0.0, 1.0] の範囲で指定してください．")
        if alpha < 0.0:
            raise ValueError("alpha は 0 以上で指定してください．")
        if miss_weight < 0.0:
            raise ValueError("miss_weight は 0 以上で指定してください．")

        self.samples = list(samples)
        self.alpha = float(alpha)
        self.cap_ratio = float(cap_ratio)
        self.cap_weight = float(cap_weight)
        self.recall_th = float(recall_th)
        self.balance_datasets = bool(balance_datasets)
        self.miss_weight = float(miss_weight)
        self.min_safe_alpha = self.compute_min_safe_alpha(
            self.cap_ratio, self.cap_weight
        )

        # データセットごとのインデックス構造を事前構築（評価ループでの辞書参照を回避）
        self.dataset_names: List[str] = []
        ds_to_id: Dict[str, int] = {}
        self.sample_ds_ids: List[int] = []
        self.dataset_sample_indices: Dict[str, List[int]] = {}
        for idx, s in enumerate(self.samples):
            ds = s.dataset
            if ds not in ds_to_id:
                ds_to_id[ds] = len(self.dataset_names)
                self.dataset_names.append(ds)
                self.dataset_sample_indices[ds] = []
            self.sample_ds_ids.append(ds_to_id[ds])
            self.dataset_sample_indices[ds].append(idx)

        # ランダムノイズ出力が正の期待スコアを取らないか検証 (原点傾きチェック)
        if self.alpha < self.min_safe_alpha - 1e-9:
            msg = (
                f"alpha={self.alpha:.4f} はランダムノイズ耐性の下限 "
                f"min_safe_alpha={self.min_safe_alpha:.4f} "
                f"(cap_weight={self.cap_weight}, cap_ratio={self.cap_ratio}) "
                f"を下回っています．ノイズ出力が全黒(0.0)より高スコアになる恐れがあります．"
            )
            if strict_noise_check:
                raise ValueError(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

    @staticmethod
    def compute_min_safe_alpha(cap_ratio: float, cap_weight: float) -> float:
        """スコア関数 s(r) の原点における傾き s'(0) を返す．"""
        return (cap_weight / cap_ratio) + (1.0 - cap_weight)

    @property
    def mode_name(self) -> str:
        if self.cap_weight == 0.0 or self.cap_ratio == 1.0:
            return "linear"
        if self.cap_weight == 1.0:
            return "hard_cap"
        return "soft_cap"

    @property
    def num_datasets(self) -> int:
        return len(self.dataset_names)

    def _compute_box_scores(self, raw_fills: np.ndarray) -> np.ndarray:
        if self.cap_weight == 0.0 or self.cap_ratio == 1.0:
            return raw_fills
        capped = np.minimum(raw_fills / np.float32(self.cap_ratio), np.float32(1.0))
        if self.cap_weight == 1.0:
            return capped
        w = np.float32(self.cap_weight)
        return w * capped + np.float32(1.0 - self.cap_weight) * raw_fills

    def evaluate_single_pred(
        self, pred: np.ndarray, sample: SampleData
    ) -> Tuple[float, float, int, int, int, int]:
        """
        1枚の予測2値画像 (uint8 {0, 255}) を評価し，Micro集計用の生統計量を返す．
        戻り値:
          (sum_box_score, sum_raw_fill, detected_count, num_objects, fp_pixels, bg_pixels)
        """
        num_objects = int(sample.areas.size)

        # 1. FPR用のFPピクセル数 (純粋な背景領域のうち白と予測された画素数)
        fp_pixels = int(cv2.countNonZero(cv2.bitwise_and(pred, sample.bg_mask)))

        if num_objects == 0:
            return 0.0, 0.0, 0, 0, fp_pixels, sample.bg_pixels

        # 2. 積分画像による全BBoxの白ピクセル数一括計算
        _, pred_01 = cv2.threshold(pred, 0, 1, cv2.THRESH_BINARY)
        ii = cv2.integral(pred_01, sdepth=cv2.CV_32S)

        white_counts = (
            ii[sample.y2, sample.x2]
            - ii[sample.y1, sample.x2]
            - ii[sample.y2, sample.x1]
            + ii[sample.y1, sample.x1]
        )

        raw_fills = white_counts.astype(np.float32) / sample.areas
        box_scores = self._compute_box_scores(raw_fills)

        sum_score = float(np.sum(box_scores))
        sum_raw = float(np.sum(raw_fills))
        detected = int(np.count_nonzero(raw_fills >= self.recall_th))

        return (
            sum_score,
            sum_raw,
            detected,
            num_objects,
            fp_pixels,
            sample.bg_pixels,
        )

    def _aggregate(
        self,
        total_score: float,
        total_raw: float,
        total_detected: int,
        total_objects: int,
        total_fp: int,
        total_bg: int,
    ) -> EvalResult:
        mean_score = total_score / total_objects if total_objects > 0 else 0.0
        mean_raw = total_raw / total_objects if total_objects > 0 else 0.0
        obj_recall = total_detected / total_objects if total_objects > 0 else 0.0
        fpr = total_fp / total_bg if total_bg > 0 else 0.0
        fitness = mean_score - self.alpha * fpr
        # 変更: 見落とした物体（r < recall_th）の割合を減点する．物体が無いときは減点しない
        if self.miss_weight > 0.0 and total_objects > 0:
            fitness -= self.miss_weight * (1.0 - obj_recall)

        return EvalResult(
            fitness=fitness,
            mean_box_score=mean_score,
            mean_raw_fill=mean_raw,
            fpr=fpr,
            obj_recall=obj_recall,
            num_objects=total_objects,
        )

    def _aggregate_buckets(
        self,
        ds_score: List[float],
        ds_raw: List[float],
        ds_det: List[int],
        ds_obj: List[int],
        ds_fp: List[int],
        ds_bg: List[int],
        ds_cnt: List[int],
    ) -> Tuple[EvalResult, Dict[str, EvalResult]]:
        per_dataset: Dict[str, EvalResult] = {}
        active_results: List[EvalResult] = []

        for d_id, ds_name in enumerate(self.dataset_names):
            if ds_cnt[d_id] == 0:
                continue
            r = self._aggregate(
                ds_score[d_id],
                ds_raw[d_id],
                ds_det[d_id],
                ds_obj[d_id],
                ds_fp[d_id],
                ds_bg[d_id],
            )
            per_dataset[ds_name] = r
            active_results.append(r)

        if not active_results:
            empty = self._aggregate(0.0, 0.0, 0, 0, 0, 0)
            return empty, per_dataset

        if self.balance_datasets and len(active_results) > 1:
            n = float(len(active_results))
            mean_score = sum(r.mean_box_score for r in active_results) / n
            mean_raw = sum(r.mean_raw_fill for r in active_results) / n
            fpr = sum(r.fpr for r in active_results) / n
            obj_recall = sum(r.obj_recall for r in active_results) / n
            fitness = sum(r.fitness for r in active_results) / n
            total_objects = sum(r.num_objects for r in active_results)
            overall = EvalResult(
                fitness=fitness,
                mean_box_score=mean_score,
                mean_raw_fill=mean_raw,
                fpr=fpr,
                obj_recall=obj_recall,
                num_objects=total_objects,
            )
            return overall, per_dataset

        overall = self._aggregate(
            sum(ds_score),
            sum(ds_raw),
            sum(ds_det),
            sum(ds_obj),
            sum(ds_fp),
            sum(ds_bg),
        )
        return overall, per_dataset

    def evaluate_predictions_detailed(
        self,
        preds: Sequence[np.ndarray],
        sample_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[EvalResult, Dict[str, EvalResult]]:
        """予測画像リストに対する全体スコアおよびデータセット別スコアを算出する．"""
        indices = (
            range(len(self.samples)) if sample_indices is None else sample_indices
        )

        k = len(self.dataset_names)
        ds_score = [0.0] * k
        ds_raw = [0.0] * k
        ds_det = [0] * k
        ds_obj = [0] * k
        ds_fp = [0] * k
        ds_bg = [0] * k
        ds_cnt = [0] * k

        for pred, idx in zip(preds, indices):
            s_box, s_raw, det, n_obj, fp, bg = self.evaluate_single_pred(
                pred, self.samples[idx]
            )
            d_id = self.sample_ds_ids[idx]
            ds_score[d_id] += s_box
            ds_raw[d_id] += s_raw
            ds_det[d_id] += det
            ds_obj[d_id] += n_obj
            ds_fp[d_id] += fp
            ds_bg[d_id] += bg
            ds_cnt[d_id] += 1

        return self._aggregate_buckets(
            ds_score, ds_raw, ds_det, ds_obj, ds_fp, ds_bg, ds_cnt
        )

    def evaluate_predictions(
        self,
        preds: Sequence[np.ndarray],
        sample_indices: Optional[Sequence[int]] = None,
    ) -> EvalResult:
        """予測画像リストに対する全体スコアを算出する．"""
        overall, _ = self.evaluate_predictions_detailed(preds, sample_indices)
        return overall

    def evaluate_genome_detailed(
        self,
        genome: PyramidCGPGenome,
        sample_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[EvalResult, Dict[str, EvalResult]]:
        """CGP個体を評価し，全体スコアおよびデータセット別スコアを返す．"""
        indices = (
            range(len(self.samples)) if sample_indices is None else sample_indices
        )

        k = len(self.dataset_names)
        ds_score = [0.0] * k
        ds_raw = [0.0] * k
        ds_det = [0] * k
        ds_obj = [0] * k
        ds_fp = [0] * k
        ds_bg = [0] * k
        ds_cnt = [0] * k

        for idx in indices:
            sample = self.samples[idx]
            pred = genome.forward(sample.pyramid)
            s_box, s_raw, det, n_obj, fp, bg = self.evaluate_single_pred(pred, sample)
            d_id = self.sample_ds_ids[idx]
            ds_score[d_id] += s_box
            ds_raw[d_id] += s_raw
            ds_det[d_id] += det
            ds_obj[d_id] += n_obj
            ds_fp[d_id] += fp
            ds_bg[d_id] += bg
            ds_cnt[d_id] += 1

        return self._aggregate_buckets(
            ds_score, ds_raw, ds_det, ds_obj, ds_fp, ds_bg, ds_cnt
        )

    def evaluate_genome(
        self,
        genome: PyramidCGPGenome,
        sample_indices: Optional[Sequence[int]] = None,
    ) -> EvalResult:
        """CGP個体をデータセット（または指定サブセット）で評価する．"""
        overall, _ = self.evaluate_genome_detailed(genome, sample_indices)
        return overall


if __name__ == "__main__":
    # 単体テスト: 3モードの比較・ノイズ耐性チェック・複数データセット等重み平均の検証
    rng_np = np.random.default_rng(42)
    h, w = 512, 512
    dummy_bgr = rng_np.integers(0, 256, (h, w, 3), dtype=np.uint8)
    boxes = [(50, 50, 20, 20), (200, 150, 100, 80)]

    bg_mask = np.full((h, w), 255, dtype=np.uint8)
    gt_pred = np.zeros((h, w), dtype=np.uint8)
    half_gt = np.zeros((h, w), dtype=np.uint8)
    for x, y, bw, bh in boxes:
        bg_mask[y : y + bh, x : x + bw] = 0
        gt_pred[y : y + bh, x : x + bw] = 255
        half_gt[y : y + bh, x : x + bw // 2] = 255

    sample = SampleData(
        name="dummy.png",
        pyramid=build_pyramid_inputs(dummy_bgr, num_levels=3),
        bg_mask=bg_mask,
        bg_pixels=int(cv2.countNonZero(bg_mask)),
        x1=np.array([b[0] for b in boxes], dtype=np.int32),
        y1=np.array([b[1] for b in boxes], dtype=np.int32),
        x2=np.array([b[0] + b[2] for b in boxes], dtype=np.int32),
        y2=np.array([b[1] + b[3] for b in boxes], dtype=np.int32),
        areas=np.array([b[2] * b[3] for b in boxes], dtype=np.float32),
        dataset="DS_A",
    )

    all_black = np.zeros((h, w), dtype=np.uint8)
    all_white = np.full((h, w), 255, dtype=np.uint8)
    rand_50 = (rng_np.random((h, w)) < 0.5).astype(np.uint8) * 255

    configs = [
        ("Linear  (w=0.0, a=1.2)", dict(cap_weight=0.0, cap_ratio=0.5, alpha=1.2)),
        ("SoftCap (w=0.5, a=1.5)", dict(cap_weight=0.5, cap_ratio=0.5, alpha=1.5)),
        ("HardCap (w=1.0, a=2.0)", dict(cap_weight=1.0, cap_ratio=0.5, alpha=2.0)),
    ]

    for label, cfg in configs:
        ev = DatasetEvaluator([sample], **cfg)
        print(f"=== {label} [mode={ev.mode_name}, min_safe_alpha={ev.min_safe_alpha:.2f}] ===")
        for name, pred in [
            ("All Black ", all_black),
            ("All White ", all_white),
            ("Random 50%", rand_50),
            ("Half GT   ", half_gt),
            ("Perfect GT", gt_pred),
        ]:
            res = ev.evaluate_predictions([pred])
            print(
                f"  {name}: fitness={res.fitness:+.4f}, "
                f"box_score={res.mean_box_score:.4f}, raw_fill={res.mean_raw_fill:.4f}, fpr={res.fpr:.4f}"
            )

    print("\n=== 複数データセット等重み平均 vs Micro平均の検証 ===")
    # DS_A は物体10個(全検出), DS_B は物体1個(全見逃し)
    many_boxes = [(10 + i * 30, 10, 20, 20) for i in range(10)]
    bg_a = np.full((h, w), 255, dtype=np.uint8)
    pred_a = np.zeros((h, w), dtype=np.uint8)
    for x, y, bw, bh in many_boxes:
        bg_a[y : y + bh, x : x + bw] = 0
        pred_a[y : y + bh, x : x + bw] = 255
    s_a = SampleData(
        name="a.png",
        pyramid=sample.pyramid,
        bg_mask=bg_a,
        bg_pixels=int(cv2.countNonZero(bg_a)),
        x1=np.array([b[0] for b in many_boxes], dtype=np.int32),
        y1=np.array([b[1] for b in many_boxes], dtype=np.int32),
        x2=np.array([b[0] + b[2] for b in many_boxes], dtype=np.int32),
        y2=np.array([b[1] + b[3] for b in many_boxes], dtype=np.int32),
        areas=np.array([b[2] * b[3] for b in many_boxes], dtype=np.float32),
        dataset="DS_A",
    )
    s_b = SampleData(
        name="b.png",
        pyramid=sample.pyramid,
        bg_mask=bg_mask,
        bg_pixels=sample.bg_pixels,
        x1=sample.x1[:1],
        y1=sample.y1[:1],
        x2=sample.x2[:1],
        y2=sample.y2[:1],
        areas=sample.areas[:1],
        dataset="DS_B",
    )
    ev_bal = DatasetEvaluator([s_a, s_b], alpha=1.2, balance_datasets=True)
    ev_mic = DatasetEvaluator([s_a, s_b], alpha=1.2, balance_datasets=False)
    res_bal, per_ds = ev_bal.evaluate_predictions_detailed([pred_a, all_black])
    res_mic = ev_mic.evaluate_predictions([pred_a, all_black])
    print(f"  Balanced (期待 0.5000): fitness={res_bal.fitness:+.4f}, per_ds={ {k: round(v.fitness, 4) for k, v in per_ds.items()} }")
    print(f"  Micro    (期待 0.9091): fitness={res_mic.fitness:+.4f}")

    print("\n=== 危険な alpha 設定の検出テスト ===")
    try:
        DatasetEvaluator([sample], cap_weight=1.0, cap_ratio=0.5, alpha=1.5)
    except ValueError as e:
        print(f"期待通り検出されました: {e}")