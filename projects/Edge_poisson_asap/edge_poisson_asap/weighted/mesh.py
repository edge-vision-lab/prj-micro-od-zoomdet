"""
重み付きポアソン変形の部品（メッシュ・辺・重み・連立方程式・裏返りの判定）
置き場所: projects/Edge_poisson_asap/edge_poisson_asap/weighted/mesh.py（旧 poisson_weighted_mesh.py）

ベースにした元コード: 作成者の「4隅外積制約付き」コード（B）の SquareMeshDeformer。
B のメソッドを、クラスの外の関数として次のように対応させた（名前は B のまま）。
  - _build_edges            : 水平・垂直の全エッジを列挙（B は for 文 -> ここでは配列計算）
  - _build_corner_triplets  : 全セルの4隅の3点組（B と同じ並び）
  - _build_reduced_system   : 自由ノードに関する縮約した連立方程式（B と同じ式）
  - check_flipped_cells     : 4隅の外積でセルの裏返り・非凸を判定（B と同じ判定）

B からの変更点
  - 正方形（n x n）だけでなく、縦 N x 横 M のメッシュに対応
  - y は下向き（今のコードと同じ。外積の値は B と同じ数値になるので判定は変わらない）
  - for 文をやめて配列計算にした（800x600 では約48万ノード・約96万辺あるため）
  - 種類の違う辺（拡大と縮小の境目・外周に接する辺）の重み w_mix を指定できるようにした
    （None なら B と同じ「縮小側の重み」= パターンA）
  - 自由ノードを「外周以外」に固定せず、任意のマスクで指定できるようにした
    （一部の窓だけを解き直すため。weighted/solver.py を参照）
  - 追い越し（行の中で右隣より右へ、列の中で下隣より下へ行くこと）の判定 order_violations を追加
    （作成者のコード A の方法1 と同じ不等式）

座標の約束: (x, y) の順、y は下向き。ノード (r, c) の番号は r * M + c、変形前の座標は (c, r)。
"""
import numpy as np
import scipy.sparse as sp

# ノード種別（今のコード・B と同じ番号）
FIXED = 0    # 固定（外周）
EXPAND = 1   # 拡大
SHRINK = 2   # 縮小

# 辺の種類（重みと倍率を決めるための区分）
EDGE_EXPAND = 0   # 両端が拡大
EDGE_SHRINK = 1   # 両端が縮小
EDGE_MIX = 2      # それ以外（拡大と縮小の境目、外周に接する辺）


def initial_coords(N, M):
    """変形前のノード座標 (N*M, 2)。ノード (r, c) は (c, r)。"""
    X, Y = np.meshgrid(np.arange(M, dtype=float), np.arange(N, dtype=float))
    return np.column_stack([X.ravel(), Y.ravel()])


def _build_edges(N, M):
    """
    水平・垂直の全エッジを列挙する（B の _build_edges。for 文を配列計算に置き換えた）。
    Returns:
      edge_i, edge_j: 始点・終点のノード番号（水平は左 -> 右、垂直は上 -> 下）
      is_h          : 水平エッジなら True（追い越し禁止の制約で x と y のどちらを見るかに使う）
    """
    idx = np.arange(N * M).reshape(N, M)
    h_i, h_j = idx[:, :-1].ravel(), idx[:, 1:].ravel()    # 水平: 右隣との組
    v_i, v_j = idx[:-1, :].ravel(), idx[1:, :].ravel()    # 垂直: 下隣との組
    edge_i = np.concatenate([h_i, v_i])
    edge_j = np.concatenate([h_j, v_j])
    is_h = np.concatenate([np.ones(h_i.size, bool), np.zeros(v_i.size, bool)])
    return edge_i, edge_j, is_h


def _build_corner_triplets(N, M):
    """
    全セルの4隅に対応する3点組 (A, B, C) を作る（B の _build_corner_triplets と同じ並び）。
    セル (r, c) の4点: v00=左上, v10=右上, v11=右下, v01=左下（y 下向きでの位置）
      3点組: (v00, v10, v11), (v10, v11, v01), (v11, v01, v00), (v01, v00, v10)
    外積 (B-A) x (C-B) は変形前どれも +1 で、4つとも正ならセルは凸で裏返っていない。
    Returns: (4 * (N-1) * (M-1), 3)。セル (r, c) の4組は 4 * (r * (M-1) + c) 行目から並ぶ
    """
    idx = np.arange(N * M).reshape(N, M)
    v00, v10 = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    v11, v01 = idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    trip = np.stack([np.stack([v00, v10, v11], 1), np.stack([v10, v11, v01], 1),
                     np.stack([v11, v01, v00], 1), np.stack([v01, v00, v10], 1)], axis=1)
    return trip.reshape(-1, 3)


def edge_kinds(node_types, edge_i, edge_j):
    """各辺の種類（EDGE_EXPAND / EDGE_SHRINK / EDGE_MIX）。B の if 文と同じ区分。"""
    t = np.asarray(node_types).ravel()
    ti, tj = t[edge_i], t[edge_j]
    kind = np.full(edge_i.size, EDGE_MIX, dtype=np.int8)
    kind[(ti == EXPAND) & (tj == EXPAND)] = EDGE_EXPAND
    kind[(ti == SHRINK) & (tj == SHRINK)] = EDGE_SHRINK
    return kind


def edge_scales_weights(kind, s_expand, s_shrink, w_expand, w_shrink, w_mix=None):
    """
    辺ごとの目標倍率と重み（B の _build_reduced_system 内の if 文と同じ規則）:
      拡大どうし -> (s_expand, w_expand), 縮小どうし -> (s_shrink, w_shrink),
      それ以外   -> (1.0, w_mix)
    w_mix: 種類の違う辺の重み（変更: 追加）。None なら B と同じく w_shrink（パターンA）
    """
    if w_expand <= 0.0 or w_shrink <= 0.0 or (w_mix is not None and w_mix <= 0.0):
        raise ValueError("重みは正の値である必要があります")
    w_mix = w_shrink if w_mix is None else w_mix
    scale = np.choose(kind, [s_expand, s_shrink, 1.0]).astype(float)
    weight = np.choose(kind, [w_expand, w_shrink, w_mix]).astype(float)
    return scale, weight


def build_weighted_system(edge_i, edge_j, scale, weight, V0):
    """
    重み付きポアソンの正規方程式 L V = rhs を全ノードについて作る（B と同じ式）。
      G: 辺 x ノードの差分行列（辺 k の行は 始点に -1、終点に +1）
      L = G^T W G（重み付きラプラシアン。x と y で共通）
      rhs = G^T W D（D は辺ごとの目標ベクトル = 倍率 x 変形前の辺ベクトル）
    Returns: L (csr, n x n), rhs (n, 2)
    """
    E, n = edge_i.size, V0.shape[0]
    rows = np.repeat(np.arange(E), 2)
    cols = np.column_stack([edge_i, edge_j]).ravel()
    vals = np.tile([-1.0, 1.0], E)
    G = sp.csr_matrix((vals, (rows, cols)), shape=(E, n))
    D = scale[:, None] * (V0[edge_j] - V0[edge_i])
    L = (G.T @ sp.diags(weight) @ G).tocsr()
    rhs = G.T @ (weight[:, None] * D)
    return L, rhs


def _build_reduced_system(L, rhs, free_mask, V):
    """
    自由ノードだけの連立方程式 L_uu V_u = b_u を作る（B の _build_reduced_system の後半と同じ式）。
      b_u = rhs_u - L_uc V_c（固定ノードは今の位置 V のまま動かさない）
    変更: 自由ノードを「外周以外」ではなく任意のマスク free_mask で指定できるようにした。
    Returns: L_uu (csc), b_u (n_free, 2), free_idx
    """
    free_idx = np.where(free_mask)[0]
    fixed_idx = np.where(~free_mask)[0]
    L_rows = L[free_idx]
    L_uu = L_rows[:, free_idx].tocsc()
    b_u = rhs[free_idx] - L_rows[:, fixed_idx] @ V[fixed_idx]
    return L_uu, b_u, free_idx


def corner_cross(V, triplets):
    """各3点組 (A, B, C) の外積 (B-A) x (C-B)。セルの4隅の向きの判定に使う。"""
    e1 = V[triplets[:, 1]] - V[triplets[:, 0]]
    e2 = V[triplets[:, 2]] - V[triplets[:, 1]]
    return e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]


def check_flipped_cells(V, N, M, triplets=None, eps=0.0):
    """
    セルの4隅の外積の最小値が eps 以下のセルを True にした (N-1, M-1) を返す（B と同じ判定）。
    eps=0 なら裏返り・非凸。制約の下限（例 0.05）を渡すと「制約を満たしていないセル」になる。
    """
    if triplets is None:
        triplets = _build_corner_triplets(N, M)
    cross = corner_cross(V, triplets)
    return cross.reshape(N - 1, M - 1, 4).min(axis=2) <= eps


def order_violations(V, edge_i, edge_j, is_h, eps):
    """
    追い越しの判定（作成者のコード A の方法1 と同じ不等式）:
      水平エッジ: x_右 - x_左 >= eps、垂直エッジ: y_下 - y_上 >= eps
    これを満たさない（= 隣のノードを追い越した、または近づきすぎた）辺を True にして返す。
    """
    d = V[edge_j] - V[edge_i]
    gap = np.where(is_h, d[:, 0], d[:, 1])
    return gap < eps - 1e-9


def edges_to_cells(bad_edge, edge_i, edge_j, N, M):
    """
    辺の判定結果を、その辺の近くのセル (N-1, M-1) の判定に直す（窓の場所を決めるため）。
    水平の辺 (r, c)-(r, c+1) はセル (r-1, c) と (r, c)、垂直の辺はセル (r, c-1) と (r, c) に含まれる。
    窓の場所を決めるだけなので、ここでは辺の始点の左上側の4セルをまとめて印を付ける（少し広めになる）。
    """
    cells = np.zeros((N - 1, M - 1), bool)
    if not bad_edge.any():
        return cells
    ri, ci = np.divmod(edge_i[bad_edge], M)
    rj, cj = np.divmod(edge_j[bad_edge], M)
    # 辺の両端を含むセルの左上の候補: (min r - 1 .. min r, min c - 1 .. min c) のうち範囲内
    r0, c0 = np.minimum(ri, rj), np.minimum(ci, cj)
    for dr in (-1, 0):
        for dc in (-1, 0):
            r, c = r0 + dr, c0 + dc
            ok = (r >= 0) & (r < N - 1) & (c >= 0) & (c < M - 1)
            cells[r[ok], c[ok]] = True
    return cells