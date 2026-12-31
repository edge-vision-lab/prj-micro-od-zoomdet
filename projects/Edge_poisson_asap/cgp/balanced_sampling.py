#!/usr/bin/env python3
"""
CGP の学習用・選択用の画像を，物体のクラスとサイズを考えて選ぶ．
prepare_data.py の --sampling から使う．選び方は2通りある．
  proportional : クラス・サイズなどの割合が，公式 train 全体の割合に近くなるように選ぶ（select_proportional）
  balanced     : クラス・サイズの割合が，均等に近くなるように選ぶ（select_balanced）

【変更】proportional を追加した．balanced で HERIDAL の medium を 93% から 52% に減らしたところ，
        未使用の画像で測った被覆率が下がったため，元の割合に合わせる選び方を用意した．

proportional の選び方（画像を1枚ずつ足していく）
  候補の画像を1枚足したときに，次の5つの合計が最も小さくなる画像を選ぶ（重みはすべて 1）．
    1〜4. 公式 train 全体の割合とのずれ（share_gap）
          1. クラス  2. 元画像でのサイズ（COCO の区分）  3. 縮小後の大きさ（3等分の区分）
          4. 撮影場所・動画（物体ではなく画像の枚数の割合）
    5. 1枚あたりの物体数の平均の，公式 train 全体の平均からのずれ
  3 を入れるのは，HERIDAL のように元画像でほとんどが medium だと，2 だけでは medium の中の偏りが
  わからないため．乱数で選んでも平均すれば元の割合になるが，30枚では1回ごとに偏るので，それを減らす．

balanced の選び方（画像を1枚ずつ足していく）
  候補の画像を1枚足したときに，次の5つの合計が最も小さくなる画像を選ぶ．
    1. クラスの偏り : 選んだ画像に写る物体の，クラスごとの個数の割合が均等からどれだけ離れているか
    2. サイズの偏り : 同じく，サイズ区分（small・medium・large）ごとの個数の割合の偏り
    3. 撮影場所の重なり : 同じ動画・同じ場所の画像をすでに選んでいる割合（重み SCENE_WEIGHT）
    4. 物体数のずれ : 1枚あたりの物体数の平均が，公式 train 全体の平均からずれている割合（重み COUNT_WEIGHT）
    5. 0個の区分 : まだ1個も入っていないクラス・サイズの数（重み MISSING_WEIGHT）
  クラスとサイズは別々に均等にする（クラス×サイズの組み合わせごとでは，区分が細かすぎて
  1区分あたり数個になるため）．
  3 を入れるのは，SeaDronesSee が動画のフレームなので，無いと似たフレームばかり選ぶおそれがあるため．
  4 を入れるのは，無いと均等にしやすい「物体が1〜2個の画像」ばかり選び，物体の総数が減って評価が不安定になるため．

balanced のサイズ区分は，元画像での物体の大きさを COCO の基準で分ける（small < 32²，medium < 96²，large はそれ以上）．
最終評価の AP_s / AP_m / AP_l が元画像の大きさで分けられるので，それとそろえるため．
CGP が実際に処理するのは縮小後の画像なので，縮小後の大きさの内訳も参考としてログに出す
（公式 train の物体を個数で3等分した区分．balanced の点数には使わない）．

【変更】サイズ区分を「縮小後の大きさの3等分」から「元画像の COCO 区分」に変えた．

balanced では，少ないクラス・サイズを学習用が使い切ると選択用で 0 個になるので，学習用が使えるのは
クラス・サイズごとに公式 train の物体の TRAIN_MAX_SHARE まで とする．

置き場所: projects/Edge_poisson_asap/cgp/balanced_sampling.py
動作確認（projects/Edge_poisson_asap/ で実行．乱数で作った仮の物体を使う）:
  python -m cgp.balanced_sampling
"""

from collections import Counter
from dataclasses import dataclass
import random
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

SIZE_NAMES = ("small", "medium", "large")   # サイズ区分の名前（元画像での COCO の区分）
SIZE_EDGES = (32.0, 96.0)                   # 区分の境界．元画像での √(幅×高さ) (px)
RESIZED_NAMES = ("小", "中", "大")          # 縮小後の大きさの区分（balanced では参考表示だけに使う）
TRAIN_MAX_SHARE = 0.5                       # 学習用が使ってよい物体の割合の上限（クラス・サイズごと）
SCENE_WEIGHT = 0.5                # 撮影場所の重なりの重み（クラス・サイズの偏りを優先するため 1 より小さくする）
MISSING_WEIGHT = 1.0              # 0個の区分1つあたりの重み（0個を無くすことを最優先にする）
COUNT_WEIGHT = 0.5                # 物体数のずれの重み（クラス・サイズの偏りを優先するため 1 より小さくする）


@dataclass(frozen=True)
class ImageItem:
    """選ぶときに使う，画像1枚分の情報"""
    labels: Tuple[str, ...]     # 物体ごとのクラス名
    sizes: Tuple[float, ...]    # 物体ごとの元画像での大きさ √(幅×高さ) (px)
    resized_sizes: Tuple[float, ...]   # 物体ごとの縮小後の大きさ √(幅×高さ) (px)．参考表示用
    scene: str                  # 撮影場所・動画の名前


def compute_resized_edges(items: Sequence[ImageItem]) -> List[float]:
    """縮小後の大きさを，全物体の個数で3等分する境界（2個）を返す（参考表示用）．"""
    all_sizes = np.concatenate([np.asarray(it.resized_sizes, dtype=np.float64) for it in items])
    return [float(v) for v in np.quantile(all_sizes, [1 / 3, 2 / 3])]


def count_matrices(
    items: Sequence[ImageItem], class_names: Sequence[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """画像ごとの物体の個数を (画像数, クラス数) と (画像数, サイズ区分数) の配列にする．"""
    class_id = {name: i for i, name in enumerate(class_names)}
    class_cnt = np.zeros((len(items), len(class_names)), dtype=np.float64)
    size_cnt = np.zeros((len(items), len(SIZE_NAMES)), dtype=np.float64)
    for row, it in enumerate(items):
        for label in it.labels:
            class_cnt[row, class_id[label]] += 1
        # 境界より小さければ 小，境界以上なら次の区分
        for b in np.searchsorted(SIZE_EDGES, it.sizes, side="right"):
            size_cnt[row, b] += 1
    return class_cnt, size_cnt


def imbalance(counts: np.ndarray) -> np.ndarray:
    """
    区分ごとの個数（最後の軸が区分）から偏りを求める．0 = 完全に均等，1 = 1つの区分だけ．
    区分が1つしかないとき（HERIDAL のクラスなど）は偏りようがないので 0 を返す．
    """
    k = counts.shape[-1]
    if k <= 1:
        return np.zeros(counts.shape[:-1])
    ratio = counts / counts.sum(axis=-1, keepdims=True)
    return ((ratio - 1.0 / k) ** 2).sum(axis=-1) / (1.0 - 1.0 / k)


def count_resized(items: Sequence[ImageItem], edges: Sequence[float]) -> np.ndarray:
    """画像ごとの物体の個数を，縮小後の大きさの区分ごとに数えて (画像数, 区分数) の配列にする．"""
    return np.array([
        np.bincount(np.searchsorted(edges, it.resized_sizes, side="right"), minlength=len(RESIZED_NAMES))
        for it in items
    ], dtype=np.float64)


def share_gap(counts: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    区分ごとの個数（最後の軸が区分）の割合と，目標の割合 target とのずれを求める．
    差の絶対値の合計の半分（全変動距離）．0 = 完全に一致，1 = まったく重ならない．
    例えば 0.1 なら，全体の 10% を別の区分に入れ替えれば目標と一致する．
    """
    ratio = counts / counts.sum(axis=-1, keepdims=True)
    return 0.5 * np.abs(ratio - target).sum(axis=-1)


def _pick_proportional(
    n_pick: int,
    order: Sequence[int],
    used: Set[int],
    matrices: Sequence[np.ndarray],
    n_objects: np.ndarray,
) -> List[int]:
    """
    学習用または選択用の1つ分を，全体の割合とのずれが最も小さくなる画像から順に n_pick 枚選ぶ．
    matrices : 割合を合わせたいもの（クラス・サイズなど）ごとの，(画像数, 区分数) の個数の配列
    n_objects: 画像ごとの物体数
    """
    targets = [m.sum(axis=0) / m.sum() for m in matrices]   # 公式 train 全体の割合（目標）
    sums = [np.zeros(m.shape[1]) for m in matrices]          # 選んだ画像の個数の合計
    mean_objects = float(n_objects.mean())                   # 全体の，1枚あたりの物体数の平均
    picked: List[int] = []
    for _ in range(n_pick):
        # まだ使っていない画像だけを候補にする（学習用と選択用の重なりもここで防ぐ）
        cand = np.array([i for i in order if i not in used], dtype=np.int64)
        if cand.size == 0:
            break
        # 1枚あたりの物体数のずれ（この画像を足した後の平均と，全体の平均を比べる）
        per_image = (n_objects[picked].sum() + n_objects[cand]) / (len(picked) + 1)
        score = np.abs(per_image / mean_objects - 1.0)
        # クラス・サイズなどの割合のずれを足す
        for m, target, total in zip(matrices, targets, sums):
            score = score + share_gap(total + m[cand], target)
        # 同点なら order（シードで並べ替えた順）で先の画像になる
        best = int(cand[int(np.argmin(score))])
        picked.append(best)
        used.add(best)
        for m, total in zip(matrices, sums):
            total += m[best]
    return picked


def _check_items(items: Sequence[ImageItem]) -> None:
    """物体が無い画像や，クラスと大きさの個数が合わない画像があれば止める．"""
    if any(
        len(it.labels) == 0 or not len(it.labels) == len(it.sizes) == len(it.resized_sizes)
        for it in items
    ):
        raise ValueError("物体が無い画像，またはクラスと大きさの個数が違う画像があります．")


def select_proportional(
    items: Sequence[ImageItem], num_train: int, num_val: int, rng: random.Random
) -> Tuple[List[int], List[int], List[str]]:
    """
    公式 train 全体の割合に合わせて，学習用と選択用の画像を重ならないように選ぶ．
    学習用を先に選び終えるので，num_val だけを変えても学習用の画像は変わらない．
    Returns: (学習用の番号, 選択用の番号, クラス名の一覧)
    """
    _check_items(items)
    class_names = sorted({label for it in items for label in it.labels})
    class_cnt, size_cnt = count_matrices(items, class_names)
    resized_cnt = count_resized(items, compute_resized_edges(items))
    # 撮影場所は画像の枚数で割合を合わせるので，画像ごとに該当する場所だけ 1 にする
    scene_names = sorted({it.scene for it in items})
    scene_cnt = np.zeros((len(items), len(scene_names)))
    scene_cnt[np.arange(len(items)), [scene_names.index(it.scene) for it in items]] = 1.0

    matrices = [class_cnt, size_cnt, resized_cnt, scene_cnt]
    n_objects = class_cnt.sum(axis=1)
    order = list(range(len(items)))
    rng.shuffle(order)
    used: Set[int] = set()
    train_idx = _pick_proportional(num_train, order, used, matrices, n_objects)
    val_idx = _pick_proportional(num_val, order, used, matrices, n_objects)
    return train_idx, val_idx, class_names


def _pick_one_split(
    n_pick: int,
    order: Sequence[int],
    used: Set[int],
    class_cnt: np.ndarray,
    size_cnt: np.ndarray,
    scenes: Sequence[str],
    mean_objects: float,
    max_share: float = 1.0,
) -> List[int]:
    """学習用または選択用の1つ分を，偏りが最も小さくなる画像から順に n_pick 枚選ぶ．

    max_share: クラス・サイズごとに，全体の物体のうち使ってよい割合の上限（1.0 なら上限なし）．
    """
    picked: List[int] = []
    class_sum = np.zeros(class_cnt.shape[1])   # 選んだ画像の，クラスごとの個数の合計
    size_sum = np.zeros(size_cnt.shape[1])     # 同じく，サイズ区分ごとの個数の合計
    scene_used: Counter = Counter()            # 撮影場所ごとの，選んだ枚数

    # クラス・サイズごとの，使ってよい個数の上限（1個しか無い区分でも選べるよう最低 1）
    class_cap = np.maximum(class_cnt.sum(axis=0) * max_share, 1.0)
    size_cap = np.maximum(size_cnt.sum(axis=0) * max_share, 1.0)

    for _ in range(n_pick):
        # まだ使っていない画像だけを候補にする（学習用と選択用の重なりもここで防ぐ）
        cand = np.array([i for i in order if i not in used], dtype=np.int64)
        if cand.size == 0:
            break
        # 足すと上限を超える画像を候補から外す（全部外れるときは，枚数を優先して外さない）
        within = (
            (class_sum + class_cnt[cand] <= class_cap).all(axis=1)
            & (size_sum + size_cnt[cand] <= size_cap).all(axis=1)
        )
        if within.any():
            cand = cand[within]
        scene_share = np.array([scene_used[scenes[i]] for i in cand]) / max(1, len(picked))
        # この画像を足した後の，1枚あたりの物体数の平均と，全体の平均とのずれ（1 で頭打ち）
        per_image = (class_sum.sum() + class_cnt[cand].sum(axis=1)) / (len(picked) + 1)
        count_gap = np.minimum(np.abs(per_image / mean_objects - 1.0), 1.0)
        # この画像を足した後も 1 個も入っていない，クラス・サイズの区分の数
        n_missing = (
            (class_sum + class_cnt[cand] == 0).sum(axis=1)
            + (size_sum + size_cnt[cand] == 0).sum(axis=1)
        )
        score = (
            imbalance(class_sum + class_cnt[cand])
            + imbalance(size_sum + size_cnt[cand])
            + SCENE_WEIGHT * scene_share
            + COUNT_WEIGHT * count_gap
            + MISSING_WEIGHT * n_missing
        )
        # 同点なら order（シードで並べ替えた順）で先の画像になる
        best = int(cand[int(np.argmin(score))])
        picked.append(best)
        used.add(best)
        class_sum += class_cnt[best]
        size_sum += size_cnt[best]
        scene_used[scenes[best]] += 1
    return picked


def select_balanced(
    items: Sequence[ImageItem], num_train: int, num_val: int, rng: random.Random
) -> Tuple[List[int], List[int], List[str]]:
    """
    均等に近くなるように，学習用と選択用の画像を重ならないように選ぶ．
    学習用を先に選び終えるので，num_val だけを変えても学習用の画像は変わらない．
    Returns: (学習用の番号, 選択用の番号, クラス名の一覧)
    """
    _check_items(items)
    class_names = sorted({label for it in items for label in it.labels})
    class_cnt, size_cnt = count_matrices(items, class_names)
    scenes = [it.scene for it in items]

    mean_objects = float(class_cnt.sum() / len(items))   # 1枚あたりの物体数の平均

    order = list(range(len(items)))
    rng.shuffle(order)
    used: Set[int] = set()
    train_idx = _pick_one_split(
        num_train, order, used, class_cnt, size_cnt, scenes, mean_objects, TRAIN_MAX_SHARE
    )
    val_idx = _pick_one_split(num_val, order, used, class_cnt, size_cnt, scenes, mean_objects)
    return train_idx, val_idx, class_names


def summarize(
    items: Sequence[ImageItem], class_names: Sequence[str], resized_edges: Sequence[float]
) -> Dict:
    """選んだ画像の内訳（枚数・場所の数・クラス別とサイズ別の個数）をまとめる（ログと meta.json 用）．"""
    class_cnt, size_cnt = count_matrices(items, class_names)
    # 縮小後の大きさの区分ごとの個数（参考）
    resized_cnt = count_resized(items, resized_edges).sum(axis=0)
    return {
        "images": len(items),
        "scenes": len({it.scene for it in items}),
        "objects": int(class_cnt.sum()),
        "class_counts": {n: int(c) for n, c in zip(class_names, class_cnt.sum(axis=0))},
        "size_counts": {n: int(c) for n, c in zip(SIZE_NAMES, size_cnt.sum(axis=0))},
        "resized_size_counts": {n: int(c) for n, c in zip(RESIZED_NAMES, resized_cnt)},
    }


def format_summary(title: str, summary: Dict) -> str:
    """summarize の結果を，割合(%)を付けた文字列にする．"""
    total = max(1, summary["objects"])

    def join(counts: Dict[str, int]) -> str:
        return ", ".join(f"{k}={v}({100 * v / total:.0f}%)" for k, v in counts.items())

    return (
        f"  [{title}] 画像 {summary['images']}枚, 撮影場所 {summary['scenes']}, 物体 {summary['objects']}個\n"
        f"      クラス: {join(summary['class_counts'])}\n"
        f"      サイズ（元画像）: {join(summary['size_counts'])}\n"
        f"      参考・縮小後の大きさ: {join(summary['resized_size_counts'])}"
    )


def find_missing(all_summary: Dict, part_summary: Dict) -> List[str]:
    """公式 train にはあるのに，選んだ画像に 1 個も無いクラス・サイズの名前を返す．"""
    return [
        name
        for key in ("class_counts", "size_counts")
        for name, cnt in all_summary[key].items()
        if cnt > 0 and part_summary[key][name] == 0
    ]


if __name__ == "__main__":
    # 動作確認: クラスの割合を偏らせた仮の画像 2000 枚から選び，内訳を元の割合と比べる
    demo_rng = np.random.default_rng(0)
    names, probs = ["swimmer", "boat", "jetski", "life_saving", "buoy"], [0.64, 0.23, 0.04, 0.02, 0.07]
    demo: List[ImageItem] = []
    for i in range(2000):
        n = int(demo_rng.integers(1, 13))
        orig = demo_rng.lognormal(3.8, 0.8, size=n)          # 元画像での大きさ
        scale = float(demo_rng.choice([0.15, 0.21, 0.42]))   # 画像ごとの縮小率
        demo.append(ImageItem(
            labels=tuple(str(v) for v in demo_rng.choice(names, size=n, p=probs)),
            sizes=tuple(float(v) for v in orig),
            resized_sizes=tuple(float(v * scale) for v in orig),
            scene=f"video{i // 100}",
        ))
    edges = compute_resized_edges(demo)
    print(f"縮小後の大きさの区分の境界: {edges[0]:.1f}px, {edges[1]:.1f}px")
    total = summarize(demo, sorted(names), edges)
    print(format_summary("全体", total))
    for mode, select in (("proportional", select_proportional), ("balanced", select_balanced)):
        print(f"=== {mode} ===")
        tr, va, cls = select(demo, 30, 50, random.Random(42))
        tr2, _, _ = select(demo, 30, 15, random.Random(42))
        for title, idx in (("学習用", tr), ("選択用", va)):
            part = summarize([demo[i] for i in idx], cls, edges)
            print(format_summary(title, part))
            print(f"      0個の区分: {find_missing(total, part)}（期待 []）")
        print(f"学習用と選択用の重なり: {len(set(tr) & set(va))}枚（期待 0）")
        print(f"選択用の枚数を変えても学習用は同じ: {tr == tr2}（期待 True）")