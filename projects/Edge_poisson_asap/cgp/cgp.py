#!/usr/bin/env python3
"""
3層ピラミッド共有DAG + 層別2値化・統合 + 後段2値DAG のCGP実装．

【変更（パッケージ化）】
  projects/Edge_poisson_asap/cgp/ パッケージに置くため，同じパッケージ内の filters を
  相対 import（from .filters import ...）に変更した．処理の中身は変更なし．
  動作確認は projects/Edge_poisson_asap/ で `python -m cgp.cgp` として実行する．

【変更（突然変異で変える数を選べるようにした）】
  mutate に n_active（変える「使われている設定」の数）を追加した．既定は1で，以前と同じ動作．
  2 にすると，使われている設定が2か所変わるまで変異を続ける（Cui ら 2022 の Multi-n を参考にした．
  論文は部品の数で数えるが，ここでは設定の数で数える）．
  理由: 行き詰まった遺伝子では，1か所の変更で良くなる子がほとんど無かったため．
"""

from dataclasses import dataclass
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

# 変更: 同じパッケージ内の filters を相対 import する
from .filters import (
    BACK_FILTERS,
    BINARIZE_SPECS,
    FRONT_FILTERS,
    INPUT_CHANNEL_NAMES,
    FilterSpec,
)


@dataclass
class NodeGene:
    func_idx: int
    in0: int
    in1: int
    param_idx: int

    def copy(self) -> "NodeGene":
        return NodeGene(self.func_idx, self.in0, self.in1, self.param_idx)

    def to_dict(self) -> Dict[str, int]:
        return {
            "func_idx": self.func_idx,
            "in0": self.in0,
            "in1": self.in1,
            "param_idx": self.param_idx,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, int]) -> "NodeGene":
        return cls(
            func_idx=int(d["func_idx"]),
            in0=int(d["in0"]),
            in1=int(d["in1"]),
            param_idx=int(d["param_idx"]),
        )


@dataclass
class BinGene:
    method_idx: int
    param_idx: int

    def copy(self) -> "BinGene":
        return BinGene(self.method_idx, self.param_idx)

    def to_dict(self) -> Dict[str, int]:
        return {"method_idx": self.method_idx, "param_idx": self.param_idx}

    @classmethod
    def from_dict(cls, d: Dict[str, int]) -> "BinGene":
        return cls(
            method_idx=int(d["method_idx"]),
            param_idx=int(d["param_idx"]),
        )


def _trace_active_dag(
    nodes: Sequence[NodeGene],
    out_idx: int,
    n_inputs: int,
    filters: Sequence[FilterSpec],
) -> Tuple[List[int], Set[int]]:
    """
    出力インデックスから逆探索し，
    (活性ノードインデックスの昇順リスト, 使用された入力インデックス集合) を返す．
    """
    active_nodes: Set[int] = set()
    used_inputs: Set[int] = set()
    stack: List[int] = [out_idx]

    while stack:
        idx = stack.pop()
        if idx < n_inputs:
            used_inputs.add(idx)
            continue

        node_pos = idx - n_inputs
        if node_pos in active_nodes:
            continue

        active_nodes.add(node_pos)
        gene = nodes[node_pos]
        spec = filters[gene.func_idx]
        stack.append(gene.in0)
        if spec.arity == 2:
            stack.append(gene.in1)

    return sorted(active_nodes), used_inputs


def _run_dag(
    inputs: Sequence[np.ndarray],
    nodes: Sequence[NodeGene],
    active_node_positions: Sequence[int],
    out_idx: int,
    filters: Sequence[FilterSpec],
) -> np.ndarray:
    """活性ノードのみを実行し，出力画像を返す．"""
    n_inputs = len(inputs)
    if out_idx < n_inputs:
        return inputs[out_idx]

    buf: Dict[int, np.ndarray] = {i: inputs[i] for i in range(n_inputs)}
    for pos in active_node_positions:
        gene = nodes[pos]
        spec = filters[gene.func_idx]
        param = spec.param_choices[gene.param_idx]
        if spec.arity == 1:
            buf[n_inputs + pos] = spec.fn(buf[gene.in0], param)
        else:
            buf[n_inputs + pos] = spec.fn(buf[gene.in0], buf[gene.in1], param)

    return buf[out_idx]


class PyramidCGPGenome:
    """
    3層ピラミッド共有DAG（前段）＋層別2値化・統合＋2値処理DAG（後段）の個体．
    """

    def __init__(
        self,
        n_front: int = 12,
        n_back: int = 8,
        num_levels: int = 3,
        n_in_channels: int = len(INPUT_CHANNEL_NAMES),
        merge_mode: str = "learned",  # "learned" | "or" | "majority"
        front_nodes: Optional[List[NodeGene]] = None,
        front_out_idx: Optional[int] = None,
        bin_genes: Optional[List[BinGene]] = None,
        back_nodes: Optional[List[NodeGene]] = None,
        back_out_idx: Optional[int] = None,
        rng: Optional[random.Random] = None,
    ):
        if merge_mode not in ("learned", "or", "majority"):
            raise ValueError(f"未対応の merge_mode です: {merge_mode}")

        self.n_front = n_front
        self.n_back = n_back
        self.num_levels = num_levels
        self.n_in_channels = n_in_channels
        self.merge_mode = merge_mode
        self.n_back_inputs = num_levels if merge_mode == "learned" else 1

        r = rng or random.Random()

        if front_nodes is None:
            self.front_nodes = [
                self._random_node(n_in_channels + i, FRONT_FILTERS, r)
                for i in range(n_front)
            ]
        else:
            self.front_nodes = front_nodes

        if front_out_idx is None:
            # 初期状態は前段ノードの出力から選ぶ
            self.front_out_idx = r.randrange(n_in_channels, n_in_channels + n_front)
        else:
            self.front_out_idx = front_out_idx

        if bin_genes is None:
            self.bin_genes = [self._random_bin_gene(r) for _ in range(num_levels)]
        else:
            self.bin_genes = bin_genes

        if back_nodes is None:
            self.back_nodes = [
                self._random_node(self.n_back_inputs + i, BACK_FILTERS, r)
                for i in range(n_back)
            ]
        else:
            self.back_nodes = back_nodes

        if back_out_idx is None:
            self.back_out_idx = r.randrange(
                self.n_back_inputs, self.n_back_inputs + n_back
            )
        else:
            self.back_out_idx = back_out_idx

        self._invalidate_cache()

    @staticmethod
    def _random_node(
        max_in_idx: int, filters: Sequence[FilterSpec], rng: random.Random
    ) -> NodeGene:
        func_idx = rng.randrange(len(filters))
        spec = filters[func_idx]
        in0 = rng.randrange(max_in_idx)
        in1 = rng.randrange(max_in_idx)
        param_idx = rng.randrange(len(spec.param_choices))
        return NodeGene(func_idx, in0, in1, param_idx)

    @staticmethod
    def _random_bin_gene(rng: random.Random) -> BinGene:
        method_idx = rng.randrange(len(BINARIZE_SPECS))
        spec = BINARIZE_SPECS[method_idx]
        param_idx = rng.randrange(len(spec.param_choices))
        return BinGene(method_idx, param_idx)

    def _invalidate_cache(self) -> None:
        self._active_cache: Optional[Tuple[List[int], List[int], List[int]]] = None

    def copy(self) -> "PyramidCGPGenome":
        return PyramidCGPGenome(
            n_front=self.n_front,
            n_back=self.n_back,
            num_levels=self.num_levels,
            n_in_channels=self.n_in_channels,
            merge_mode=self.merge_mode,
            front_nodes=[n.copy() for n in self.front_nodes],
            front_out_idx=self.front_out_idx,
            bin_genes=[b.copy() for b in self.bin_genes],
            back_nodes=[n.copy() for n in self.back_nodes],
            back_out_idx=self.back_out_idx,
        )

    def get_active_structure(self) -> Tuple[List[int], List[int], List[int]]:
        """
        (前段の活性ノード位置リスト, 使用するピラミッド層リスト, 後段の活性ノード位置リスト)
        を計算してキャッシュする．
        """
        if self._active_cache is not None:
            return self._active_cache

        active_back, used_back_inputs = _trace_active_dag(
            self.back_nodes, self.back_out_idx, self.n_back_inputs, BACK_FILTERS
        )

        if self.merge_mode == "learned":
            used_levels = sorted(used_back_inputs)
        else:
            # 固定統合の場合は，統合入力(0)が参照されていれば全層を使用する
            used_levels = list(range(self.num_levels)) if 0 in used_back_inputs else []

        if used_levels:
            active_front, _ = _trace_active_dag(
                self.front_nodes,
                self.front_out_idx,
                self.n_in_channels,
                FRONT_FILTERS,
            )
        else:
            active_front = []

        self._active_cache = (active_front, used_levels, active_back)
        return self._active_cache

    def forward(self, pyramid_inputs: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
        """
        事前構築した3層ピラミッド入力から，最終的な2値画像 (uint8 {0, 255}) を生成する．
        pyramid_inputs[level][channel_idx] は float32 (H_l, W_l)．
        """
        active_front, used_levels, active_back = self.get_active_structure()
        base_h, base_w = pyramid_inputs[0][0].shape[:2]

        # 1. 各層の前段DAG実行 + 2値化 + 元解像度へ拡大
        bin_maps: Dict[int, np.ndarray] = {}
        for lv in used_levels:
            feat = _run_dag(
                pyramid_inputs[lv],
                self.front_nodes,
                active_front,
                self.front_out_idx,
                FRONT_FILTERS,
            )
            bg = self.bin_genes[lv]
            bspec = BINARIZE_SPECS[bg.method_idx]
            bparam = bspec.param_choices[bg.param_idx]
            bmap = bspec.fn(feat, bparam)

            if lv > 0:
                bmap = cv2.resize(
                    bmap, (base_w, base_h), interpolation=cv2.INTER_NEAREST
                )
            bin_maps[lv] = bmap

        # 2. 後段DAGへの入力準備（統合）
        if self.merge_mode == "learned":
            # 未使用層はダミー(None)を入れ，活性ノード実行時は参照されない
            back_inputs: List[np.ndarray] = [
                bin_maps[lv]
                if lv in bin_maps
                else np.zeros((base_h, base_w), dtype=np.uint8)
                for lv in range(self.num_levels)
            ]
        elif self.merge_mode == "or":
            merged = np.zeros((base_h, base_w), dtype=np.uint8)
            for lv in used_levels:
                merged = cv2.bitwise_or(merged, bin_maps[lv])
            back_inputs = [merged]
        else:  # "majority"
            if used_levels:
                votes = np.zeros((base_h, base_w), dtype=np.uint8)
                for lv in used_levels:
                    votes += (bin_maps[lv] > 0).astype(np.uint8)
                threshold = (len(used_levels) // 2) + 1
                merged = np.where(votes >= threshold, np.uint8(255), np.uint8(0))
            else:
                merged = np.zeros((base_h, base_w), dtype=np.uint8)
            back_inputs = [merged]

        # 3. 後段（2値処理）DAGの実行
        out = _run_dag(
            back_inputs,
            self.back_nodes,
            active_back,
            self.back_out_idx,
            BACK_FILTERS,
        )
        return out

    # =================================================================
    # 突然変異 (Single Active Mutation / 確率的ポイントミューテーション)
    # =================================================================

    def _build_locus_list(self) -> List[Tuple[str, int, str]]:
        """
        突然変異可能な全遺伝子座のリストを返す．
        各要素: (section, index, field)
        """
        loci: List[Tuple[str, int, str]] = []
        for i in range(self.n_front):
            loci.append(("front", i, "func"))
            loci.append(("front", i, "in0"))
            loci.append(("front", i, "in1"))
            loci.append(("front", i, "param"))
        loci.append(("front_out", 0, "out"))

        for lv in range(self.num_levels):
            loci.append(("bin", lv, "method"))
            loci.append(("bin", lv, "param"))

        for i in range(self.n_back):
            loci.append(("back", i, "func"))
            loci.append(("back", i, "in0"))
            loci.append(("back", i, "in1"))
            loci.append(("back", i, "param"))
        loci.append(("back_out", 0, "out"))
        return loci

    def _is_locus_active(
        self,
        locus: Tuple[str, int, str],
        active_front: Set[int],
        used_levels: Set[int],
        active_back: Set[int],
    ) -> bool:
        sec, idx, field = locus
        if sec == "front":
            if idx not in active_front:
                return False
            if field == "in1" and FRONT_FILTERS[self.front_nodes[idx].func_idx].arity == 1:
                return False
            return True
        if sec == "front_out":
            return len(used_levels) > 0
        if sec == "bin":
            return idx in used_levels
        if sec == "back":
            if idx not in active_back:
                return False
            if field == "in1" and BACK_FILTERS[self.back_nodes[idx].func_idx].arity == 1:
                return False
            return True
        if sec == "back_out":
            return True
        return False

    def _mutate_single_locus(
        self, locus: Tuple[str, int, str], rng: random.Random
    ) -> bool:
        """
        指定した1遺伝子座を別の値へ変異させる．値が実際に変化したら True を返す．
        """
        sec, idx, field = locus

        if sec in ("front", "back"):
            is_front = sec == "front"
            nodes = self.front_nodes if is_front else self.back_nodes
            filters = FRONT_FILTERS if is_front else BACK_FILTERS
            n_in = self.n_in_channels if is_front else self.n_back_inputs
            gene = nodes[idx]

            if field == "func":
                if len(filters) <= 1:
                    return False
                old = gene.func_idx
                new = rng.randrange(len(filters) - 1)
                if new >= old:
                    new += 1
                gene.func_idx = new
                # フィルタ変更時はパラメータも有効範囲から再選択
                gene.param_idx = rng.randrange(len(filters[new].param_choices))
                return True

            if field in ("in0", "in1"):
                max_in = n_in + idx
                if max_in <= 1:
                    return False
                old = gene.in0 if field == "in0" else gene.in1
                new = rng.randrange(max_in - 1)
                if new >= old:
                    new += 1
                if field == "in0":
                    gene.in0 = new
                else:
                    gene.in1 = new
                return True

            if field == "param":
                n_params = len(filters[gene.func_idx].param_choices)
                if n_params <= 1:
                    return False
                old = gene.param_idx
                new = rng.randrange(n_params - 1)
                if new >= old:
                    new += 1
                gene.param_idx = new
                return True

        if sec == "front_out":
            max_out = self.n_in_channels + self.n_front
            if max_out <= 1:
                return False
            old = self.front_out_idx
            new = rng.randrange(max_out - 1)
            if new >= old:
                new += 1
            self.front_out_idx = new
            return True

        if sec == "bin":
            bg = self.bin_genes[idx]
            if field == "method":
                if len(BINARIZE_SPECS) <= 1:
                    return False
                old = bg.method_idx
                new = rng.randrange(len(BINARIZE_SPECS) - 1)
                if new >= old:
                    new += 1
                bg.method_idx = new
                bg.param_idx = rng.randrange(len(BINARIZE_SPECS[new].param_choices))
                return True
            if field == "param":
                n_params = len(BINARIZE_SPECS[bg.method_idx].param_choices)
                if n_params <= 1:
                    return False
                old = bg.param_idx
                new = rng.randrange(n_params - 1)
                if new >= old:
                    new += 1
                bg.param_idx = new
                return True

        if sec == "back_out":
            max_out = self.n_back_inputs + self.n_back
            if max_out <= 1:
                return False
            old = self.back_out_idx
            new = rng.randrange(max_out - 1)
            if new >= old:
                new += 1
            self.back_out_idx = new
            return True

        return False

    def mutate(
        self,
        rng: random.Random,
        single_active: bool = True,
        mutation_rate: float = 0.08,
        n_active: int = 1,   # 変更: 変える「使われている設定」の数
    ) -> "PyramidCGPGenome":
        """
        子個体を生成して突然変異を適用する．
          - single_active=True: GoldmanのSingle Active Mutation
            (活性遺伝子が n_active 個変わるまでランダムな遺伝子座を変異．中立的変異も同時に起きる)
            活性かどうかは，変異前の構造で判定する
          - single_active=False: 各遺伝子座を確率 mutation_rate で変異
        """
        child = self.copy()
        active_f, used_l, active_b = child.get_active_structure()
        active_f_set = set(active_f)
        used_l_set = set(used_l)
        active_b_set = set(active_b)

        loci = child._build_locus_list()

        if single_active:
            # 変更: n_active か所変わるまで続ける．同じ場所を2回数えないよう，変えた場所は選び直す
            changed_active: Set[Tuple[str, int, str]] = set()
            for _ in range(1000 * n_active):
                locus = rng.choice(loci)
                if locus in changed_active:
                    continue
                is_active = child._is_locus_active(
                    locus, active_f_set, used_l_set, active_b_set
                )
                changed = child._mutate_single_locus(locus, rng)
                if changed and is_active:
                    changed_active.add(locus)
                    if len(changed_active) >= n_active:
                        break
        else:
            for locus in loci:
                if rng.random() < mutation_rate:
                    child._mutate_single_locus(locus, rng)

        child._invalidate_cache()
        return child

    # =================================================================
    # シリアライズ・人間可読な構造表示
    # =================================================================

    def to_dict(self) -> Dict:
        return {
            "n_front": self.n_front,
            "n_back": self.n_back,
            "num_levels": self.num_levels,
            "n_in_channels": self.n_in_channels,
            "merge_mode": self.merge_mode,
            "front_nodes": [n.to_dict() for n in self.front_nodes],
            "front_out_idx": self.front_out_idx,
            "bin_genes": [b.to_dict() for b in self.bin_genes],
            "back_nodes": [n.to_dict() for n in self.back_nodes],
            "back_out_idx": self.back_out_idx,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "PyramidCGPGenome":
        return cls(
            n_front=int(d["n_front"]),
            n_back=int(d["n_back"]),
            num_levels=int(d["num_levels"]),
            n_in_channels=int(d["n_in_channels"]),
            merge_mode=str(d["merge_mode"]),
            front_nodes=[NodeGene.from_dict(x) for x in d["front_nodes"]],
            front_out_idx=int(d["front_out_idx"]),
            bin_genes=[BinGene.from_dict(x) for x in d["bin_genes"]],
            back_nodes=[NodeGene.from_dict(x) for x in d["back_nodes"]],
            back_out_idx=int(d["back_out_idx"]),
        )

    def describe(self) -> str:
        """活性ノードのみの処理パイプラインをテキストで返す．"""
        active_front, used_levels, active_back = self.get_active_structure()
        lines: List[str] = []

        def f_name(idx: int) -> str:
            if idx < self.n_in_channels:
                return f"In[{INPUT_CHANNEL_NAMES[idx]}]"
            return f"F{idx - self.n_in_channels}"

        lines.append("=== Front DAG (Shared across pyramid levels) ===")
        for pos in active_front:
            g = self.front_nodes[pos]
            spec = FRONT_FILTERS[g.func_idx]
            p = spec.param_choices[g.param_idx]
            p_str = "" if p is None else f", p={p}"
            if spec.arity == 1:
                lines.append(f"  F{pos} = {spec.name}({f_name(g.in0)}{p_str})")
            else:
                lines.append(
                    f"  F{pos} = {spec.name}({f_name(g.in0)}, {f_name(g.in1)}{p_str})"
                )
        lines.append(f"  FrontOut -> {f_name(self.front_out_idx)}")

        lines.append(f"=== Binarize & Merge (mode={self.merge_mode}) ===")
        for lv in used_levels:
            bg = self.bin_genes[lv]
            bspec = BINARIZE_SPECS[bg.method_idx]
            bp = bspec.param_choices[bg.param_idx]
            bp_str = "" if bp is None else f"(p={bp})"
            lines.append(f"  BinL{lv} = {bspec.name}{bp_str}(FrontOut @ 1/{2**lv})")

        def b_name(idx: int) -> str:
            if idx < self.n_back_inputs:
                return f"BinL{idx}" if self.merge_mode == "learned" else "Merged"
            return f"B{idx - self.n_back_inputs}"

        lines.append("=== Back DAG (Binary post-processing) ===")
        for pos in active_back:
            g = self.back_nodes[pos]
            spec = BACK_FILTERS[g.func_idx]
            p = spec.param_choices[g.param_idx]
            p_str = "" if p is None else f", p={p}"
            if spec.arity == 1:
                lines.append(f"  B{pos} = {spec.name}({b_name(g.in0)}{p_str})")
            else:
                lines.append(
                    f"  B{pos} = {spec.name}({b_name(g.in0)}, {b_name(g.in1)}{p_str})"
                )
        lines.append(f"  FinalOut -> {b_name(self.back_out_idx)}")
        return "\n".join(lines)


if __name__ == "__main__":
    # 単体動作確認テスト
    from .filters import build_pyramid_inputs  # 変更: 相対 import

    rng = random.Random(0)
    dummy_bgr = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
    pyr = build_pyramid_inputs(dummy_bgr, num_levels=3)

    genome = PyramidCGPGenome(n_front=12, n_back=8, merge_mode="learned", rng=rng)
    out = genome.forward(pyr)
    print(genome.describe())
    print(f"Output shape: {out.shape}, dtype: {out.dtype}, white px: {np.sum(out > 0)}")

    child = genome.mutate(rng, single_active=True)
    out_c = child.forward(pyr)
    print(f"Mutated output white px: {np.sum(out_c > 0)}")