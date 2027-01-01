#!/usr/bin/env python3
"""
CGP の学習で使う「島」と「子の作り方」．train.py から呼ぶ．

【島】
  別々の出発点から，別々に進化する小さな集団（親1つと，その子）．
  前半は複数の島を別々に進め，途中（merge_gen）で選択用の点数が最も良い島だけを残す．
  後半は，残った島の親1つから全部の子を作る．
    理由: 出発点によって途中で行き詰まることがあり，結果がシードで大きく変わるため．

【子の作り方】
  子のうち num_double 個は「使われている設定」を2か所，残りは1か所変えて作る．
    理由: 行き詰まった遺伝子では，1か所の変更で良くなる子がほとんど無かったため
          （tools/check_mutation.py で確認）．1か所の子は細かな調整のために残す．

島が1つで num_double=0 なら，以前の (1+lambda)-ES と同じ動きになる．

動作確認: projects/Edge_poisson_asap/ で `python -m cgp.islands`
"""

from dataclasses import dataclass
import random
from typing import Callable, List, Optional, Sequence, Tuple

from .cgp import PyramidCGPGenome
from .evaluator import EvalResult

# 遺伝子の一覧を受け取り，学習用の画像での採点結果を同じ順で返す関数
EvalFn = Callable[[Sequence[PyramidCGPGenome]], List[EvalResult]]


@dataclass
class Island:
    """1つの島．親1つと，その採点結果を持つ．"""

    index: int                            # 島の番号（0から）
    rng: random.Random                    # この島だけで使う乱数
    parent: PyramidCGPGenome
    parent_res: EvalResult                # 学習用の画像での採点結果
    val_res: Optional[EvalResult] = None  # 選択用の画像での，最後に採点した結果


# =====================================================================
# 設定の確認
# =====================================================================

def check_island_args(
    lam: int, num_double: int, num_islands: int, merge_gen: Optional[int],
    generations: int, mutation_mode: str, batch_size: int,
) -> Optional[int]:
    """
    島と子の数の指定が正しいかを確かめる．
    Returns: 島を1つに絞る世代（島が1つなら None）
    """
    if num_islands < 1:
        raise ValueError("--islands は1以上にしてください．")
    if not 0 <= num_double <= lam:
        raise ValueError("--num-double は 0 以上，--lam 以下にしてください．")
    if num_double > 0 and mutation_mode != "sam":
        raise ValueError("--num-double は --mutation-mode sam のときだけ使えます．")
    if num_islands == 1:
        return None

    # 島の間で子の数に差がつかないよう，割り切れる数だけを許す
    if lam % num_islands or num_double % num_islands:
        raise ValueError(
            f"--lam ({lam}) と --num-double ({num_double}) は，--islands ({num_islands}) で割り切れる数にしてください．"
        )
    if batch_size > 0:
        raise ValueError("--islands を2以上にするときは，ミニバッチ (--batch-size) は使えません．")
    if merge_gen is None:
        merge_gen = generations // 2
    if not 1 <= merge_gen < generations:
        raise ValueError(f"--merge-gen ({merge_gen}) は 1 以上，--generations ({generations}) 未満にしてください．")
    return merge_gen


# =====================================================================
# 島を作る・進める・絞る
# =====================================================================

def island_rng(seed: int, index: int, main_rng: random.Random) -> random.Random:
    """
    島ごとの乱数を返す．島0は以前と同じ乱数（main_rng）を使う．
    ほかの島は，シード42の島1とシード43の島0などが同じにならないよう，文字列で区別する．
    """
    return main_rng if index == 0 else random.Random(f"{seed}-island{index}")


def create_island(
    index: int, rng: random.Random, init_pop: int,
    new_genome: Callable[[random.Random], PyramidCGPGenome], eval_fn: EvalFn,
) -> Island:
    """ランダムな個体を init_pop 個作り，学習用の点数が最も高いものを親にする．"""
    candidates = [new_genome(rng) for _ in range(max(1, init_pop))]
    results = eval_fn(candidates)
    best = 0
    for i, res in enumerate(results):
        if res.fitness > results[best].fitness:   # 同点なら先に作った方
            best = i
    return Island(index, rng, candidates[best], results[best])


def make_children(
    island: Island, num_children: int, num_double: int, single_active: bool, mutation_rate: float
) -> List[PyramidCGPGenome]:
    """親から子を作る．先に1か所変える子，その後に2か所変える子を num_double 個作る．"""
    num_single = num_children - num_double
    return [
        island.parent.mutate(
            island.rng,
            single_active=single_active,
            mutation_rate=mutation_rate,
            n_active=1 if i < num_single else 2,
        )
        for i in range(num_children)
    ]


def update_parent(
    island: Island, children: Sequence[PyramidCGPGenome], results: Sequence[EvalResult]
) -> bool:
    """
    最も良い子が親と同点以上なら，親を入れ替える（CGPの中立的進化）．
    同点の子が複数あるときは，後に作った子を使う（以前と同じ）．
    Returns: 親を入れ替えたら True
    """
    best = 0
    for i, res in enumerate(results):
        if res.fitness >= results[best].fitness:
            best = i
    if results[best].fitness < island.parent_res.fitness:
        return False
    island.parent = children[best]
    island.parent_res = results[best]
    return True


def evolve_one_generation(
    islands: Sequence[Island], lam: int, num_double: int,
    single_active: bool, mutation_rate: float, eval_fn: EvalFn,
) -> List[Island]:
    """
    全部の島を1世代進める．lam と num_double は全部の島の合計で，島の数で等分する．
    空いているCPUが出ないよう，全部の島の子をまとめて並列に採点する．
    Returns: 親が入れ替わった島
    """
    per_island = lam // len(islands)
    double_per_island = num_double // len(islands)
    children = [
        make_children(isl, per_island, double_per_island, single_active, mutation_rate)
        for isl in islands
    ]
    results = eval_fn([c for group in children for c in group])
    return [
        isl for k, isl in enumerate(islands)
        if update_parent(isl, children[k], results[k * per_island:(k + 1) * per_island])
    ]


def leading_island(islands: Sequence[Island]) -> Island:
    """学習用の点数が最も高い島を返す（ログに代表として書く島）．"""
    return max(islands, key=lambda isl: isl.parent_res.fitness)


def choose_island(islands: Sequence[Island]) -> Tuple[Island, str]:
    """
    残す島を1つ選ぶ．選択用の点数で選び，選択用の画像が無いときだけ学習用の点数で選ぶ．
    学習用で選ばないのは，学習用の画像に合わせすぎた島を残さないため．
    Returns: (残す島, 何で選んだか)
    """
    if all(isl.val_res is not None for isl in islands):
        return max(islands, key=lambda isl: isl.val_res.fitness), "選択用の点数"
    return leading_island(islands), "学習用の点数"


# =====================================================================
# 動作確認
# =====================================================================

def _demo_eval(genomes: Sequence[PyramidCGPGenome]) -> List[EvalResult]:
    """画像を使わない仮の点数（使われている部品の数が5個に近いほど高い）．"""
    results = []
    for g in genomes:
        front, _, back = g.get_active_structure()
        fit = -abs(len(front) + len(back) - 5) / 5.0
        results.append(EvalResult(fit, 0.0, 0.0, 0.0, 0.0, 0))
    return results


if __name__ == "__main__":
    main_rng = random.Random(42)
    demo = [
        create_island(k, island_rng(42, k, main_rng), 3, lambda r: PyramidCGPGenome(rng=r), _demo_eval)
        for k in range(2)
    ]
    print("出発点:", [round(isl.parent_res.fitness, 2) for isl in demo])
    for _ in range(50):
        evolve_one_generation(demo, 8, 6, True, 0.08, _demo_eval)
    print("50世代後:", [round(isl.parent_res.fitness, 2) for isl in demo])
    kept, reason = choose_island(demo)
    print(f"残す島: 島{kept.index}（{reason}で選択）")