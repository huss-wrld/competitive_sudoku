#  (C) Copyright Wieger Wesselink 2021. Distributed under the GPL-3.0-or-later
#  Software License, (See accompanying file LICENSE or copy at
#  https://www.gnu.org/licenses/gpl-3.0.txt)

"""
team09 - Assignment 2 agent.

Design
------
* Fast in-place board representation (bitmasks per row/column/block, incremental
  region-empty counters, incremental "reachable cell" counters, Zobrist hash).
* Own sudoku solver (bitmask backtracking + MRV).  Used to
    - verify that a root move keeps the puzzle solvable (so we never waste a turn
      on a taboo move), and
    - optionally restrict the search to ONE concrete solution of the puzzle
      ("solution mode": branching factor drops from <=N values to 1 per cell).
* Negamax alpha-beta with iterative deepening, transposition table, move ordering
  (scoring moves first, "poisoned" moves last) and a quiescence search over
  region-completing moves.
* Static evaluation = weighted sum of a small feature vector.  The weights are
  the chromosome optimised by the genetic algorithm in ga/train_ga.py.

The search value is "future points for the side to move" + heuristic terms, i.e.
accumulated scores are NOT part of the value (they are added move by move as
`pts`).  This keeps transposition-table entries independent of the score history.
"""

import random

import competitive_sudoku.sudokuai
from competitive_sudoku.sudoku import GameState, Move

PTS = (0, 1, 3, 7)          # points for completing 0, 1, 2, 3 regions
INF = float('inf')

FEATURE_NAMES = (
    'mobility',      # (#allowed empty cells me) - (#opponent)
    'exclusive',     # cells only I can reach - cells only the opponent can reach
    'best_gain',     # best immediate region-completion points: me - opponent
    'n_captures',    # number of region-completing moves: me - opponent
    'n_two_left',    # regions with exactly two empty cells (tempo / danger)
    'parity',        # parity of the number of empty cells (tempo)
    'contested',     # cells reachable by both players
)
# Hand-tuned starting point (the GA replaces this by evolved values).
#DEFAULT_WEIGHTS = (0.05, 0.05, 0.5, 0.3, -0.1, 0.0, 0.0)
DEFAULT_WEIGHTS = (0.0867, 1.4755, 0.4513, 0.0926, -0.2690, -1.2285, 0.1404)

DEFAULT_CONFIG = dict(
    max_depth=None,       # None -> up to the number of empty cells (anytime)
    node_limit=None,      # None -> unlimited (the framework kills us on time-out)
    qdepth=4,             # quiescence depth (0 disables)
    solution_mode=True,   # restrict search to one solution of the puzzle
    use_tt=True,
    tt_max=400_000,
)


class _Stop(Exception):
    """Raised when the node budget is exhausted."""


class _Cap(Exception):
    """Raised when the solver node cap is hit."""


# --------------------------------------------------------------------------- #
#  Geometry (cached per region shape)                                          #
# --------------------------------------------------------------------------- #
class _Geo(object):
    def __init__(self, m, n):
        N = m * n
        NN = N * N
        self.m, self.n, self.N, self.NN = m, n, N, NN
        self.full = ((1 << (N + 1)) - 1) & ~1
        self.row = [c // N for c in range(NN)]
        self.col = [c % N for c in range(NN)]
        self.blk = [((c // N) // m) * m + (c % N) // n for c in range(NN)]
        self.row_cells = [[r * N + j for j in range(N)] for r in range(N)]
        self.col_cells = [[i * N + c for i in range(N)] for c in range(N)]
        self.blk_cells = [[] for _ in range(N)]
        for c in range(NN):
            self.blk_cells[self.blk[c]].append(c)
        self.nbrs = []
        for c in range(NN):
            r, cc = divmod(c, N)
            lst = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, c2 = r + dr, cc + dc
                    if 0 <= rr < N and 0 <= c2 < N:
                        lst.append(rr * N + c2)
            self.nbrs.append(lst)
        rng = random.Random(20260101)
        self.z = [[[rng.getrandbits(64) for _ in range(3)] for _ in range(N + 1)]
                  for _ in range(NN)]
        self.zstm = [0, rng.getrandbits(64), rng.getrandbits(64)]


_GEO = {}


def _geometry(m, n):
    g = _GEO.get((m, n))
    if g is None:
        g = _GEO[(m, n)] = _Geo(m, n)
    return g


def _popcount(x):
    try:
        return x.bit_count()
    except AttributeError:          # Python < 3.10
        return bin(x).count('1')


# --------------------------------------------------------------------------- #
#  Own sudoku solver                                                           #
# --------------------------------------------------------------------------- #
def solve_board(squares, m, n, node_cap=200_000, rng=None):
    """
    Solve the sudoku given by `squares` (flat list, 0 = empty).
    Returns (status, solution) with status 1 = solvable (solution is a flat list),
    0 = unsolvable, -1 = unknown (node cap hit; treat as 'probably solvable').
    """
    g = _geometry(m, n)
    N, NN, full = g.N, g.NN, g.full
    row, col, blk = g.row, g.col, g.blk
    rm = [0] * N
    cm = [0] * N
    bm = [0] * N
    for c in range(NN):
        v = squares[c]
        if v:
            bit = 1 << v
            if (rm[row[c]] | cm[col[c]] | bm[blk[c]]) & bit:
                return 0, None
            rm[row[c]] |= bit
            cm[col[c]] |= bit
            bm[blk[c]] |= bit
    sol = list(squares)
    nodes = [0]

    def rec(empt):
        nodes[0] += 1
        if nodes[0] > node_cap:
            raise _Cap()
        if not empt:
            return True
        best_i = -1
        best_k = 99
        best_cand = 0
        for i, c in enumerate(empt):
            cand = full & ~(rm[row[c]] | cm[col[c]] | bm[blk[c]])
            k = _popcount(cand)
            if k == 0:
                return False
            if k < best_k:
                best_k, best_i, best_cand = k, i, cand
                if k == 1:
                    break
        c = empt[best_i]
        rest = empt[:best_i] + empt[best_i + 1:]
        vals = []
        cand = best_cand
        while cand:
            low = cand & -cand
            vals.append(low.bit_length() - 1)
            cand ^= low
        if rng is not None:
            rng.shuffle(vals)
        r, cc, b = row[c], col[c], blk[c]
        for v in vals:
            bit = 1 << v
            rm[r] |= bit
            cm[cc] |= bit
            bm[b] |= bit
            sol[c] = v
            if rec(rest):
                return True
            rm[r] ^= bit
            cm[cc] ^= bit
            bm[b] ^= bit
        sol[c] = 0
        return False

    try:
        ok = rec([c for c in range(NN) if squares[c] == 0])
    except _Cap:
        return -1, None
    return (1, sol) if ok else (0, None)


# --------------------------------------------------------------------------- #
#  Mutable search position                                                     #
# --------------------------------------------------------------------------- #
class _Pos(object):
    def __init__(self, gs, solution=None):
        b = gs.board
        g = self.g = _geometry(b.m, b.n)
        N, NN = g.N, g.NN
        self.sq = list(b.squares)
        self.classic = (gs.allowed_squares1 is None or gs.allowed_squares2 is None
                        or gs.occupied_squares1 is None or gs.occupied_squares2 is None)
        self.rm = [0] * N
        self.cm = [0] * N
        self.bm = [0] * N
        self.rE = [N] * N
        self.cE = [N] * N
        self.bE = [N] * N
        self.hash = 0
        self.empties = 0
        # reachability bookkeeping (index by player 1/2)
        self.start = [None, bytearray(NN), bytearray(NN)]
        self.adj = [None, [0] * NN, [0] * NN]
        owner = [0] * NN
        if not self.classic:
            for (i, j) in gs.allowed_squares1:
                self.start[1][i * N + j] = 1
            for (i, j) in gs.allowed_squares2:
                self.start[2][i * N + j] = 1
            for (i, j) in gs.occupied_squares1:
                owner[i * N + j] = 1
            for (i, j) in gs.occupied_squares2:
                owner[i * N + j] = 2
        for c in range(NN):
            v = self.sq[c]
            if v:
                bit = 1 << v
                self.rm[g.row[c]] |= bit
                self.cm[g.col[c]] |= bit
                self.bm[g.blk[c]] |= bit
                self.rE[g.row[c]] -= 1
                self.cE[g.col[c]] -= 1
                self.bE[g.blk[c]] -= 1
                p = owner[c]
                self.hash ^= g.z[c][v][0 if self.classic else p]
                if p:
                    for nb in g.nbrs[c]:
                        self.adj[p][nb] += 1
            else:
                self.empties += 1
        # taboo values per cell
        self.tab = [0] * NN
        for mv in gs.taboo_moves:
            self.tab[mv.square[0] * N + mv.square[1]] |= 1 << mv.value
        # optional restriction to one solution
        self.solbit = None
        if solution is not None:
            self.solbit = [(1 << solution[c]) for c in range(NN)]

    # ---- move generation ------------------------------------------------- #
    def _allowed(self, c, p):
        return self.classic or self.start[p][c] or self.adj[p][c]

    def moves(self, p):
        g = self.g
        sq, rm, cm, bm, tab = self.sq, self.rm, self.cm, self.bm, self.tab
        row, col, blk, full = g.row, g.col, g.blk, g.full
        solbit = self.solbit
        classic = self.classic
        start = self.start[p]
        adj = self.adj[p]
        out = []
        for c in range(g.NN):
            if sq[c]:
                continue
            if not classic and not (start[c] or adj[c]):
                continue
            cand = full & ~(rm[row[c]] | cm[col[c]] | bm[blk[c]]) & ~tab[c]
            if solbit is not None:
                cand &= solbit[c]
            while cand:
                low = cand & -cand
                out.append((c, low.bit_length() - 1))
                cand ^= low
        return out

    def has_move(self, p):
        g = self.g
        sq, rm, cm, bm, tab = self.sq, self.rm, self.cm, self.bm, self.tab
        row, col, blk, full = g.row, g.col, g.blk, g.full
        solbit = self.solbit
        classic = self.classic
        start = self.start[p]
        adj = self.adj[p]
        for c in range(g.NN):
            if sq[c]:
                continue
            if not classic and not (start[c] or adj[c]):
                continue
            cand = full & ~(rm[row[c]] | cm[col[c]] | bm[blk[c]]) & ~tab[c]
            if solbit is not None:
                cand &= solbit[c]
            if cand:
                return True
        return False

    def captures(self, p):
        """Region-completing moves of player p: list of (cell, value, points)."""
        g = self.g
        sq, rm, cm, bm, tab = self.sq, self.rm, self.cm, self.bm, self.tab
        rE, cE, bE = self.rE, self.cE, self.bE
        row, col, blk, full = g.row, g.col, g.blk, g.full
        solbit = self.solbit
        out = []
        seen = set()
        for E, cells in ((rE, g.row_cells), (cE, g.col_cells), (bE, g.blk_cells)):
            for r in range(g.N):
                if E[r] != 1:
                    continue
                c = -1
                for c in cells[r]:
                    if sq[c] == 0:
                        break
                if c in seen:
                    continue
                seen.add(c)
                if not (self.classic or self.start[p][c] or self.adj[p][c]):
                    continue
                cand = full & ~(rm[row[c]] | cm[col[c]] | bm[blk[c]]) & ~tab[c]
                if solbit is not None:
                    cand &= solbit[c]
                if cand and not (cand & (cand - 1)):
                    pts = PTS[(rE[row[c]] == 1) + (cE[col[c]] == 1) + (bE[blk[c]] == 1)]
                    out.append((c, cand.bit_length() - 1, pts))
        return out

    # ---- make / unmake --------------------------------------------------- #
    def make(self, c, v, p):
        g = self.g
        r, cc, b = g.row[c], g.col[c], g.blk[c]
        rE, cE, bE = self.rE, self.cE, self.bE
        pts = PTS[(rE[r] == 1) + (cE[cc] == 1) + (bE[b] == 1)]
        bit = 1 << v
        self.sq[c] = v
        self.rm[r] |= bit
        self.cm[cc] |= bit
        self.bm[b] |= bit
        rE[r] -= 1
        cE[cc] -= 1
        bE[b] -= 1
        self.empties -= 1
        if self.classic:
            self.hash ^= g.z[c][v][0]
        else:
            self.hash ^= g.z[c][v][p]
            adj = self.adj[p]
            for nb in g.nbrs[c]:
                adj[nb] += 1
        return pts

    def unmake(self, c, v, p):
        g = self.g
        r, cc, b = g.row[c], g.col[c], g.blk[c]
        bit = 1 << v
        self.sq[c] = 0
        self.rm[r] ^= bit
        self.cm[cc] ^= bit
        self.bm[b] ^= bit
        self.rE[r] += 1
        self.cE[cc] += 1
        self.bE[b] += 1
        self.empties += 1
        if self.classic:
            self.hash ^= g.z[c][v][0]
        else:
            self.hash ^= g.z[c][v][p]
            adj = self.adj[p]
            for nb in g.nbrs[c]:
                adj[nb] -= 1

    # ---- evaluation ------------------------------------------------------ #
    def features(self, p):
        """Feature vector (see FEATURE_NAMES) from the point of view of player p."""
        g = self.g
        o = 3 - p
        sq = self.sq
        if self.classic:
            mob = excl = 0
            contested = self.empties
        else:
            sp, so = self.start[p], self.start[o]
            ap, ao = self.adj[p], self.adj[o]
            n_p = n_o = ex_p = ex_o = both = 0
            for c in range(g.NN):
                if sq[c]:
                    continue
                a = sp[c] or ap[c]
                b = so[c] or ao[c]
                if a:
                    n_p += 1
                    if b:
                        both += 1
                    else:
                        ex_p += 1
                if b:
                    n_o += 1
                    if not a:
                        ex_o += 1
            mob = n_p - n_o
            excl = ex_p - ex_o
            contested = both
        cp = self.captures(p)
        co = self.captures(o)
        gp = max((x[2] for x in cp), default=0)
        go = max((x[2] for x in co), default=0)
        n2 = 0
        for E in (self.rE, self.cE, self.bE):
            for r in range(g.N):
                if E[r] == 2:
                    n2 += 1
        return (mob, excl, gp - go, len(cp) - len(co), n2, self.empties & 1, contested)

    def evaluate(self, p, w):
        f = self.features(p)
        return (w[0] * f[0] + w[1] * f[1] + w[2] * f[2] + w[3] * f[3]
                + w[4] * f[4] + w[5] * f[5] + w[6] * f[6])


# --------------------------------------------------------------------------- #
#  The agent                                                                   #
# --------------------------------------------------------------------------- #
class SudokuAI(competitive_sudoku.sudokuai.SudokuAI):
    """
    Competitive sudoku agent: negamax alpha-beta + quiescence + own solver.
    Search parameters can be overridden per instance (used by the GA harness):
        agent.weights, agent.max_depth, agent.node_limit, agent.qdepth,
        agent.solution_mode, agent.use_tt
    """

    def __init__(self):
        super().__init__()
        self.weights = tuple(DEFAULT_WEIGHTS)
        for k, v in DEFAULT_CONFIG.items():
            setattr(self, k, v)
        self.seed = None
        self.nodes = 0
        self.tt = {}

    # ---- public entry point ---------------------------------------------- #
    def compute_best_move(self, game_state: GameState) -> None:
        p = game_state.current_player
        b = game_state.board
        N = b.N
        self.nodes = 0
        self.tt = {}
        self._verified = {}

        solution = None
        if self.solution_mode:
            rng = random.Random(self.seed) if self.seed is not None else None
            status, sol = solve_board(b.squares, b.m, b.n, rng=rng)
            if status == 1:
                solution = sol
        self.pos = pos = _Pos(game_state, solution)
        self.p = p
        self.sol_mode_active = solution is not None
        self.root_moves = pos.moves(p)
        if not self.root_moves:
            return

        # 1) instant proposal: best-looking verified move by cheap ordering
        self._order_root_by_heuristic(p)
        self._propose_from_ranking([(0, mv) for mv in self.root_moves], b)

        # 2) iterative deepening
        max_depth = self.max_depth if self.max_depth else pos.empties
        prev = {mv: 0.0 for mv in self.root_moves}
        w = self.weights
        for depth in range(1, max_depth + 1):
            order = sorted(self.root_moves, key=lambda mv: -prev[mv])
            cur = {}
            alpha = -INF
            try:
                for (c, v) in order:
                    pts = pos.make(c, v, p)
                    val = pts - self._search(3 - p, depth - 1, pts - INF, pts - alpha)
                    pos.unmake(c, v, p)
                    cur[(c, v)] = val
                    if val > alpha:
                        alpha = val
            except _Stop:
                break
            prev = cur
            ranking = sorted(((-val, i, mv) for i, (mv, val) in enumerate(cur.items())))
            self._propose_from_ranking([(r[0], r[2]) for r in ranking], b)
            if depth >= pos.empties:
                break

    # ---- proposing ------------------------------------------------------- #
    def _order_root_by_heuristic(self, p):
        pos = self.pos
        g = pos.g
        def key(mv):
            c, v = mv
            return -self._move_key(c, v)
        self.root_moves.sort(key=key)

    def _move_key(self, c, v):
        pos = self.pos
        g = pos.g
        r, cc, b = g.row[c], g.col[c], g.blk[c]
        e = (pos.rE[r], pos.cE[cc], pos.bE[b])
        pts = PTS[(e[0] == 1) + (e[1] == 1) + (e[2] == 1)]
        poison = (e[0] == 2) + (e[1] == 2) + (e[2] == 2)
        return pts * 100 - poison * 10

    def _is_safe(self, c, v, board):
        """Does playing (c, v) keep the sudoku solvable?  (cached)"""
        if self.sol_mode_active:
            return True                      # consistent with a known solution
        key = (c, v)
        res = self._verified.get(key)
        if res is None:
            sq = list(board.squares)
            sq[c] = v
            status, _ = solve_board(sq, board.m, board.n)
            res = self._verified[key] = (status != 0)
        return res

    def _propose_from_ranking(self, ranking, board):
        N = board.N
        for _, (c, v) in ranking:
            if self._is_safe(c, v, board):
                self.propose_move(Move((c // N, c % N), v))
                return
            # a taboo move: never consider it again
            if (c, v) in self.root_moves:
                self.root_moves.remove((c, v))

    # ---- search ---------------------------------------------------------- #
    def _search(self, p, depth, alpha, beta):
        self.nodes += 1
        if self.node_limit and self.nodes > self.node_limit:
            raise _Stop()
        pos = self.pos
        if pos.empties == 0:
            return 0
        alpha0 = alpha
        ttm = None
        key = pos.hash ^ pos.g.zstm[p]
        if self.use_tt:
            e = self.tt.get(key)
            if e is not None:
                ttm = e[3]
                if e[0] >= depth:
                    flag, val = e[1], e[2]
                    if flag == 0:
                        return val
                    if flag == 1:
                        if val > alpha:
                            alpha = val
                    elif val < beta:
                        beta = val
                    if alpha >= beta:
                        return val
        if depth <= 0:
            return self._quiesce(p, alpha, beta, self.qdepth)

        mv = pos.moves(p)
        if not mv:
            if not pos.has_move(3 - p):
                return 0
            return -self._search(3 - p, depth - 1, -beta, -alpha)   # pass

        g = pos.g
        rE, cE, bE = pos.rE, pos.cE, pos.bE
        row, col, blk = g.row, g.col, g.blk

        def okey(m_):
            c, v = m_
            r, cc, b = row[c], col[c], blk[c]
            a0, a1, a2 = rE[r], cE[cc], bE[b]
            k = PTS[(a0 == 1) + (a1 == 1) + (a2 == 1)] * 100 - ((a0 == 2) + (a1 == 2) + (a2 == 2)) * 10
            if m_ == ttm:
                k += 10000
            return -k
        mv.sort(key=okey)

        best = -INF
        bestmv = None
        for (c, v) in mv:
            pts = pos.make(c, v, p)
            val = pts - self._search(3 - p, depth - 1, pts - beta, pts - alpha)
            pos.unmake(c, v, p)
            if val > best:
                best = val
                bestmv = (c, v)
                if val > alpha:
                    alpha = val
                    if alpha >= beta:
                        break
        if self.use_tt:
            if len(self.tt) > self.tt_max:
                self.tt.clear()
            flag = 2 if best <= alpha0 else (1 if best >= beta else 0)
            self.tt[key] = (depth, flag, best, bestmv)
        return best

    def _quiesce(self, p, alpha, beta, qd):
        self.nodes += 1
        if self.node_limit and self.nodes > self.node_limit:
            raise _Stop()
        pos = self.pos
        if pos.empties == 0:
            return 0
        stand = pos.evaluate(p, self.weights)
        if qd <= 0 or stand >= beta:
            return stand
        if stand > alpha:
            alpha = stand
        caps = pos.captures(p)
        if not caps:
            return stand
        caps.sort(key=lambda x: -x[2])
        best = stand
        for (c, v, _) in caps:
            pts = pos.make(c, v, p)
            val = pts - self._quiesce(3 - p, pts - beta, pts - alpha, qd - 1)
            pos.unmake(c, v, p)
            if val > best:
                best = val
                if val > alpha:
                    alpha = val
                    if alpha >= beta:
                        break
        return best
