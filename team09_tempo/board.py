"""
Board geometry and the abstract game position.

Because we always play values from one known solution, an ordinary move is described by its
cell alone. Sets of cells are stored as Python integers used as bit sets (bit c = cell c),
which makes playing a move a handful of integer operations.
"""
PASS = -1                                   # move code for a deliberate pass
POINTS = (0, 1, 3, 7)                       # score for completing 0, 1, 2 or 3 regions


def bits(x):
    """The indices of the bits that are set in x."""
    out = []
    while x:
        low = x & -x
        out.append(low.bit_length() - 1)
        x ^= low
    return out


class Geometry:
    """Rows, columns, blocks and neighbours for regions of m rows by n columns."""

    def __init__(self, m, n):
        N = m * n
        self.m, self.n, self.N, self.size = m, n, N, N * N
        self.region_ids = [(c // N, N + c % N, 2 * N + (c // N) // m * m + (c % N) // n)
                           for c in range(N * N)]
        self.regions = [0] * (3 * N)
        for c, ids in enumerate(self.region_ids):
            for r in ids:
                self.regions[r] |= 1 << c
        self.cell_regions = [tuple(self.regions[r] for r in ids) for ids in self.region_ids]
        self.peers = [(a | b | d) & ~(1 << c) for c, (a, b, d) in enumerate(self.cell_regions)]
        self.neighbours = []
        for c in range(N * N):
            i, j = divmod(c, N)
            mask = 0
            for r in range(max(0, i - 1), min(N, i + 2)):
                for k in range(max(0, j - 1), min(N, j + 2)):
                    mask |= 1 << (r * N + k)
            self.neighbours.append(mask & ~(1 << c))


_cache = {}


def geometry(m, n):
    if (m, n) not in _cache:
        _cache[(m, n)] = Geometry(m, n)
    return _cache[(m, n)]


class Position:
    """
    empty       bit set of empty cells
    reach       per player: start cells and all neighbours of own cells (also filled ones)
    turn        player to move, 0 or 1
    diff        score of player 0 minus score of player 1
    pairs       bit set over the dead pairs that can still be used for a pass
    pair_reach  per player: the pairs whose cell this player can reach
    kill, near  per cell: pairs that disappear / come into reach when the cell is filled
    """
    __slots__ = ('empty', 'reach', 'turn', 'diff', 'pairs', 'pair_reach', 'geo', 'kill', 'near',
                 'n_pairs')

    @classmethod
    def from_game_state(cls, gs, geo):
        p = cls()
        N = geo.N
        p.geo = geo
        p.empty = sum(1 << c for c, v in enumerate(gs.board.squares) if v == 0)
        everything = (1 << geo.size) - 1
        p.reach = []
        for allowed, occupied in ((gs.allowed_squares1, gs.occupied_squares1),
                                  (gs.allowed_squares2, gs.occupied_squares2)):
            if allowed is None:             # classic mode: every cell is allowed
                p.reach.append(everything)
                continue
            mask = 0
            for i, j in allowed:
                mask |= 1 << (i * N + j)
            for i, j in occupied or ():
                mask |= geo.neighbours[i * N + j]
            p.reach.append(mask)
        p.turn = gs.current_player - 1
        p.diff = gs.scores[0] - gs.scores[1]
        p.pairs, p.pair_reach, p.n_pairs = 0, [0, 0], 0
        p.kill = p.near = [0] * geo.size
        return p

    @property
    def empties(self):
        return self.empty.bit_count()

    def reachable(self):
        return (self.reach[0] | self.reach[1]) & self.empty

    def set_pairs(self, pairs, solution):
        """Install the (cell, value) pairs that work as a pass."""
        geo = self.geo
        self.n_pairs = len(pairs)
        self.pairs = (1 << len(pairs)) - 1
        kill, near = [0] * geo.size, [0] * geo.size
        self.pair_reach = [0, 0]
        for i, (c, v) in enumerate(pairs):
            b = 1 << i
            kill[c] |= b
            for d in bits(geo.peers[c] & self.empty):
                if solution[d] == v:        # once v is filled in at d, v clashes at c
                    kill[d] |= b
            for d in bits(geo.neighbours[c]):
                near[d] |= b
            for p in (0, 1):
                if self.reach[p] >> c & 1:
                    self.pair_reach[p] |= b
        self.kill, self.near = kill, near

    def gain(self, c):
        e, b = self.empty, 1 << c
        x, y, z = self.geo.cell_regions[c]
        return POINTS[(e & x == b) + (e & y == b) + (e & z == b)]

    def pass_pair(self):
        """The pair to use for a pass: preferably one that the opponent could use as well."""
        mine = self.pairs & self.pair_reach[self.turn]
        shared = mine & self.pair_reach[1 - self.turn]
        x = shared or mine
        return (x & -x).bit_length() - 1 if x else None

    def child(self, move):
        q = Position()
        t = self.turn
        q.geo, q.kill, q.near, q.n_pairs = self.geo, self.kill, self.near, self.n_pairs
        q.turn = 1 - t
        if move == PASS:
            q.empty, q.reach, q.diff, q.pair_reach = self.empty, self.reach, self.diff, self.pair_reach
            q.pairs = self.pairs & ~(1 << self.pass_pair())
            return q
        g = self.gain(move)
        q.diff = self.diff + (-g if t else g)
        q.empty = self.empty & ~(1 << move)
        q.pairs = self.pairs & ~self.kill[move]
        a, b = self.reach
        pa, pb = self.pair_reach
        if t:
            q.reach = (a, b | self.geo.neighbours[move])
            q.pair_reach = (pa, pb | self.near[move])
        else:
            q.reach = (a | self.geo.neighbours[move], b)
            q.pair_reach = (pa | self.near[move], pb)
        return q
