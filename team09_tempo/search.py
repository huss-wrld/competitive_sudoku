"""
The two searches.

TreeSearch      Monte Carlo tree search. Selection, expansion and backpropagation as in the
                lecture, but a leaf is scored by the value network instead of a random playout,
                and the exploration term is weighted by a prior (PUCT, as in AlphaZero).
                A move is judged by the mean of its average result and its minimax value over
                the tree so far (implicit minimax backups, Lanctot et al., 2014).
EndgameSearch   exact alpha-beta search with a transposition table on the final score.
"""
from math import sqrt

import numpy as np

from .board import PASS, POINTS, bits


def order_moves(pos, geo):
    """Cells the player to move can fill: scoring moves first, moves that open a region last."""
    def key(c):
        two = sum((pos.empty & r).bit_count() == 2 for r in geo.cell_regions[c])
        return 3 * two - 10 * pos.gain(c)
    return sorted(bits(pos.reach[pos.turn] & pos.empty), key=key)


class Node:
    __slots__ = ('pos', 'moves', 'v0', 'prior', 'n', 'w', 'mm', 'children', 'visits', 'best')


class TreeSearch:
    BATCH = 8                               # leaves evaluated together by the network

    def __init__(self, pos, geo, c_puct, tau):
        self.c, self.tau = c_puct, tau
        self.sims = 0
        self.size = 1
        from .network import evaluate_children, outcome
        self.evaluate, self.outcome = evaluate_children, outcome
        self.root = self._expand([pos])[0]

    def _expand(self, positions):
        moves, values, offsets = self.evaluate(positions)
        nodes = []
        for i, pos in enumerate(positions):
            node = Node()
            lo, hi = offsets[i], offsets[i + 1]
            v = values[lo:hi]
            node.pos, node.moves, node.v0 = pos, moves[lo:hi], v
            node.best = float(v.max())
            p = np.exp((v - node.best) / self.tau)
            node.prior = p * (self.c / p.sum())
            node.n = np.ones(hi - lo, np.float32)       # the network's own estimate counts as a visit
            node.w = v.copy()
            node.mm = 0.5 * v                           # half the minimax value
            node.children = [None] * (hi - lo)
            node.visits = 1
            nodes.append(node)
        self.size += len(values)
        return nodes

    def run_batch(self):
        """A few simulations; a virtual loss keeps them from all choosing the same leaf."""
        leaves, paths = {}, []
        for _ in range(self.BATCH):
            node, path = self.root, []
            while True:
                i = int(((0.5 * node.w + node.prior * sqrt(node.visits)) / node.n + node.mm).argmax())
                path.append((node, i))
                node.n[i] += 1
                node.w[i] -= 1
                node.visits += 1
                child = node.children[i]
                if child is None:
                    pos = node.pos.child(int(node.moves[i]))
                    m0, m1 = pos.reach[0] & pos.empty, pos.reach[1] & pos.empty
                    if not m0 and not m1:
                        child = node.children[i] = float(self.outcome(pos.diff))   # for player 0
                    else:
                        if not (m1 if pos.turn else m0):
                            pos.turn = 1 - pos.turn                 # stuck: skipped
                        leaves[(id(node), i)] = (node, i, pos)
                        child = (id(node), i)
                        node.children[i] = child
                if type(child) is Node:
                    node = child
                    continue
                paths.append((path, child))
                break
        if leaves:
            items = list(leaves.items())
            for (key, (node, i, pos)), new in zip(items, self._expand([x[1][2] for x in items])):
                node.children[i] = new
                leaves[key] = new
        for path, end in paths:
            if type(end) is tuple:
                leaf = leaves[end]
                value = -leaf.best if leaf.pos.turn else leaf.best      # for player 0
            else:
                value = end
            best = value
            for node, i in reversed(path):
                sign = -1.0 if node.pos.turn else 1.0
                node.w[i] += 1 + sign * value
                node.mm[i] = 0.5 * sign * best
                node.best = 2.0 * float(node.mm.max())
                best = sign * node.best
            self.sims += 1

    def best_index(self):
        root = self.root
        i = int(root.n.argmax())
        if root.n[i] <= 1:
            return int(root.v0.argmax())
        return i

    def best_move(self):
        return int(self.root.moves[self.best_index()])

    def value(self):
        i = self.best_index()
        return float(self.root.w[i] / self.root.n[i])


class _Stop(Exception):
    pass


class EndgameSearch:
    def __init__(self, geo, node_cap):
        self.geo, self.cap, self.nodes = geo, node_cap, 0

    def run(self, pos, propose=None, deepen=False):
        """Best move, or None when the node limit was reached. With deepen: iterative deepening."""
        moves = order_moves(pos, self.geo)
        if pos.pass_pair() is not None:
            moves.append(PASS)
        best_move = None
        limit = pos.empties + pos.pairs.bit_count() + 2
        for depth in (range(1, limit + 1) if deepen else (limit,)):
            self.table = {}
            alpha, best_move = -10 ** 6, None
            try:
                for m in moves:
                    g = 0 if m == PASS else pos.gain(m)
                    v = g - self._search(pos.child(m), g - 10 ** 6, g - alpha, depth - 1)
                    if v > alpha:
                        alpha, best_move = v, m
            except _Stop:
                return None
            if propose:
                propose(best_move)
            moves.remove(best_move)
            moves.insert(0, best_move)
        return best_move

    def _search(self, pos, alpha, beta, depth):
        """Points still to be gained by the player to move minus those of the opponent."""
        self.nodes += 1
        if self.cap is not None and self.nodes > self.cap:
            raise _Stop
        t, e = pos.turn, pos.empty
        mine, other = pos.reach[t] & e, pos.reach[1 - t] & e
        if not mine:
            if not other:
                return 0
            pos.turn = 1 - t
            return -self._search(pos, -beta, -alpha, depth)
        if depth <= 0:                      # horizon: the best move that scores right now
            gains = {}
            for r in self.geo.regions:
                x = e & r
                if x & mine and not x & (x - 1):
                    gains[x] = gains.get(x, 0) + 1
            return POINTS[max(gains.values(), default=0)]
        p_mine, p_other = pos.pairs & pos.pair_reach[t], pos.pairs & pos.pair_reach[1 - t]
        key = (mine, other, p_mine, p_other, depth if depth < e.bit_count() else -1, e)
        lo, hi = self.table.get(key, (-10 ** 6, 10 ** 6))
        if lo >= beta or lo == hi:
            return lo
        if hi <= alpha:
            return hi
        a0, best = alpha, -10 ** 6
        cell_regions = self.geo.cell_regions
        scored = []
        x = mine
        while x:
            b = x & -x
            x ^= b
            c = b.bit_length() - 1
            s = 0
            for r in cell_regions[c]:
                k = (e & r).bit_count()
                if k == 1:
                    s -= 10
                elif k == 2:
                    s += 3
            scored.append((s, c))
        if p_mine:
            scored.append((1, PASS))
        scored.sort()
        for s, m in scored:
            g = pos.gain(m) if s < 0 else 0
            v = g - self._search(pos.child(m), g - beta, g - alpha, depth - 1)
            if v > best:
                best = v
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        break
        if best <= a0:
            hi = min(hi, best)
        elif best >= beta:
            lo = max(lo, best)
        else:
            lo = hi = best
        self.table[key] = (lo, hi)
        return best
