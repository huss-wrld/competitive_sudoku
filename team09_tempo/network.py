"""
Value network, evaluated for all children of many positions at once with NumPy.

Input: 378 binary board features and 20 numbers, always from the point of view of the player
who is to move (the board is mirrored for player 2). Two hidden layers (64 and 32 ReLU units),
tanh output in (-1, 1): the expected result. Trained with TD(lambda) by self-play.
"""
import base64

import numpy as np

from .board import PASS, geometry
from .weights import DATA, SHAPES

GEO = geometry(3, 3)
CELLS = 81
REGION = np.zeros((27, 81), np.float32)     # which cell lies in which region
NEIGHBOUR = np.zeros((81, 81), bool)
for _c in range(81):
    for _r in GEO.region_ids[_c]:
        REGION[_r, _c] = 1
    for _d in range(81):
        NEIGHBOUR[_c, _d] = GEO.neighbours[_c] >> _d & 1
REGION_T = REGION.T.copy()
POINTS = np.array([0, 1, 3, 7], np.float32)

# mirroring top and bottom: cell order and region order
FLIP = np.arange(81).reshape(9, 9)[::-1].ravel()
FLIP_R = np.array([8 - i for i in range(9)] + [9 + i for i in range(9)] +
                  [18 + (2 - i // 3) * 3 + i % 3 for i in range(9)])
FLIP_X = np.concatenate([FLIP, 81 + FLIP, 162 + FLIP] + [243 + 27 * i + FLIP_R for i in range(5)])


def _load():
    flat = np.frombuffer(base64.b85decode(DATA), np.float16).astype(np.float32)
    out, i = [], 0
    for shape in SHAPES:
        n = int(np.prod(shape))
        out.append(flat[i:i + n].reshape(shape))
        i += n
    return out


W1, B1, W2, B2, W3, B3 = _load()
W2 = W2.T.copy()


def outcome(diff):
    """Value of a finished game: win/draw/loss plus a small bonus for the margin."""
    return 0.9 * np.sign(diff) + 0.1 * np.clip(diff / 30.0, -1, 1)


def _to_bits(ints, width):
    n_bytes = (width + 7) // 8
    raw = b''.join([x.to_bytes(n_bytes, 'little') for x in ints])
    a = np.unpackbits(np.frombuffer(raw, np.uint8).reshape(-1, n_bytes), axis=1, bitorder='little')
    return a[:, :width].astype(bool)


def evaluate_children(positions, use_pass=True):
    """
    For every position (the player to move must have a move) the list of moves and their
    values for that player. Returns (moves, values, offsets); position i owns the slice
    offsets[i]:offsets[i+1].
    """
    n = len(positions)
    p0 = positions[0]
    turn = np.array([p.turn for p in positions])
    masks = []
    for p in positions:
        t, e = p.turn, p.empty
        masks += (e, p.reach[t] & e, p.reach[1 - t] & e)
    M = _to_bits(masks, CELLS).reshape(n, 3, CELLS)
    E, A, B = M[:, 0], M[:, 1], M[:, 2]     # empty, reach of the mover, reach of the opponent
    diff = np.array([-p.diff if p.turn else p.diff for p in positions], np.float32)
    single = (E.astype(np.float32) @ REGION_T) == 1
    gain = POINTS[(single.astype(np.float32) @ REGION).astype(np.intp)]

    pos_i, cell = np.nonzero(A)
    k = len(cell)
    ar = np.arange(k)
    # children after filling `cell`; the opponent is to move there
    e = E[pos_i]
    e[ar, cell] = False
    a = B[pos_i] & e
    b = (A[pos_i] | NEIGHBOUR[cell]) & e
    d = -(diff[pos_i] + gain[pos_i, cell])
    stock = np.zeros((3, k), np.float32)    # passes: child's mover, the other, shared
    pass_from = []
    if p0.n_pairs:
        w = p0.n_pairs
        ps = []
        for p in positions:
            t = p.turn
            ps += (p.pairs, p.pair_reach[t], p.pair_reach[1 - t])
        P = _to_bits(ps, w).reshape(n, 3, w)
        kill, near = _pair_tables(p0)
        alive = P[pos_i, 0] & ~kill[cell]
        s_a = P[pos_i, 2] & alive
        s_b = (P[pos_i, 1] | near[cell]) & alive
        stock[0] = np.count_nonzero(s_a, axis=1)
        stock[1] = np.count_nonzero(s_b, axis=1)
        stock[2] = np.count_nonzero(s_a & s_b, axis=1)
        if use_pass:
            pass_from = [i for i, p in enumerate(positions) if p.pairs & p.pair_reach[p.turn]]
    if pass_from:
        f = np.array(pass_from)
        e = np.concatenate([e, E[f]])
        a = np.concatenate([a, B[f]])
        b = np.concatenate([b, A[f]])
        d = np.concatenate([d, -diff[f]])
        extra = np.empty((3, len(f)), np.float32)
        for j, i in enumerate(pass_from):
            p = positions[i]
            left = p.pairs & ~(1 << p.pass_pair())
            mine, other = left & p.pair_reach[p.turn], left & p.pair_reach[1 - p.turn]
            extra[:, j] = other.bit_count(), mine.bit_count(), (mine & other).bit_count()
        stock = np.concatenate([stock, extra], axis=1)
        pos_i = np.concatenate([pos_i, f])
        cell = np.concatenate([cell, np.full(len(f), PASS)])

    # a player without a move is skipped: then the same player moves again
    sign = np.full(len(cell), -1.0, np.float32)
    flip = turn[pos_i] == 0                 # child's mover is player 2: mirror
    can_a, can_b = a.any(axis=1), b.any(axis=1)
    stuck = ~can_a & can_b
    if stuck.any():
        a[stuck], b[stuck] = b[stuck], a[stuck].copy()
        d[stuck] = -d[stuck]
        stock[:2, stuck] = stock[1::-1, stuck]
        sign[stuck] = 1.0
        flip = flip ^ stuck
    values = sign * _forward(e, a, b, d, stock, flip)
    over = ~can_a & ~can_b
    if over.any():
        values[over] = -outcome(d[over])

    order = np.argsort(pos_i, kind='stable')
    offsets = np.searchsorted(pos_i[order], np.arange(n + 1))
    return cell[order], values[order], offsets


_tables = (None, None, None)


def _pair_tables(p):
    global _tables
    if _tables[0] is not p.kill:
        _tables = (p.kill, _to_bits(p.kill, p.n_pairs), _to_bits(p.near, p.n_pairs))
    return _tables[1], _tables[2]


def _forward(e, a, b, d, stock, flip):
    k = len(d)
    X = np.empty((k, 398), np.float32)
    X[:, :81] = e
    X[:, 81:162] = a
    X[:, 162:243] = b
    left = X[:, :81] @ REGION_T             # empty cells per region
    one = left == 1
    X[:, 243:270] = one
    X[:, 270:297] = left == 2
    X[:, 297:324] = left == 3
    X[:, 324:351] = one & (X[:, 81:162] @ REGION_T == 1)      # last cell in reach of the mover
    X[:, 351:378] = one & (X[:, 162:243] @ REGION_T == 1)
    worth = X[:, 243:270] @ REGION
    gain_a = POINTS[(worth * X[:, 81:162]).max(axis=1).astype(np.intp)]
    gain_b = POINTS[(worth * X[:, 162:243]).max(axis=1).astype(np.intp)]
    n_e = X[:, :81].sum(axis=1)
    n_a = X[:, 81:162].sum(axis=1)
    n_b = X[:, 162:243].sum(axis=1)
    n_s = np.count_nonzero(a & b, axis=1)
    if flip.any():
        rows = np.nonzero(flip)[0]
        X[rows, :378] = X[rows][:, FLIP_X]
    s = np.minimum(stock, 20)
    X[:, 378] = np.clip(d / 10, -3, 3)
    X[:, 379] = np.tanh(d / 3)
    X[:, 380] = d > 0
    X[:, 381] = d < 0
    X[:, 382] = n_e % 2
    X[:, 383] = n_e / 81
    X[:, 384:387] = s.T / 10
    X[:, 387] = stock[0] == 0
    X[:, 388] = stock[1] == 0
    X[:, 389] = stock[0] > stock[1]
    X[:, 390] = stock[0] < stock[1]
    X[:, 391] = stock[2] % 2
    X[:, 392] = n_a / 20
    X[:, 393] = n_b / 20
    X[:, 394] = (n_a - n_s) / 20
    X[:, 395] = (n_b - n_s) / 20
    X[:, 396] = gain_a / 7
    X[:, 397] = gain_b / 7
    h = X @ W1
    h += B1
    np.maximum(h, 0, out=h)
    h = h @ W2
    h += B2
    np.maximum(h, 0, out=h)
    return np.tanh(h @ W3 + B3[0])
