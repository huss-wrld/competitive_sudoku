"""
Sudoku solver: depth-first search that always branches on the most constrained cell.

It answers two questions: what is a solution of the puzzle, and which legal values make the
puzzle unsolvable (those can be used as a deliberate pass).
"""
import random

from .board import bits


class _Capped(Exception):
    pass


class Solver:
    def __init__(self, geo, values):
        self.geo = geo
        self.values = values
        self.full = ((1 << (geo.N + 1)) - 2)
        self.used = [0] * (3 * geo.N)       # per region: the set of values already present
        for c, v in enumerate(values):
            if v:
                for r in geo.region_ids[c]:
                    self.used[r] |= 1 << v
        self.empty = [c for c, v in enumerate(values) if not v]

    def mask(self, c):
        a, b, d = self.geo.region_ids[c]
        return self.full & ~(self.used[a] | self.used[b] | self.used[d])

    def candidates(self, c):
        return bits(self.mask(c))

    def solve(self, node_cap=None, fixed=None, hint=None, rng=None):
        """
        A solution as a list of values, None if there is none, False if node_cap was reached.
        fixed: optional extra (cell, value); hint: a grid whose values are tried first;
        rng: visit cells and values in random order.
        """
        ids, used, full = self.geo.region_ids, self.used, self.full
        grid = list(self.values)
        left = [node_cap if node_cap is not None else 1 << 60]

        def place(c, v):
            grid[c] = v
            for r in ids[c]:
                used[r] ^= 1 << v

        def rec(cells):
            left[0] -= 1
            if left[0] < 0:
                raise _Capped
            if not cells:
                return True
            best_n = 99
            for i, c in enumerate(cells):
                a, b, d = ids[c]
                m = full & ~(used[a] | used[b] | used[d])
                n = m.bit_count()
                if n < best_n:
                    best_n, best_i, best_m = n, i, m
                    if n <= 1:
                        break
            if best_n == 0:
                return False
            c = cells[best_i]
            rest = cells[:best_i] + cells[best_i + 1:]
            options = bits(best_m)
            if rng is not None:
                rng.shuffle(options)
            if hint is not None and best_m >> hint[c] & 1:
                options.remove(hint[c])
                options.insert(0, hint[c])
            for v in options:
                place(c, v)
                if rec(rest):
                    return True
                place(c, v)
            return False

        saved = list(used)
        cells = self.empty
        if fixed:
            place(*fixed)
            cells = [c for c in cells if c != fixed[0]]
        if rng is not None:
            cells = rng.sample(cells, len(cells))
        try:
            return grid if rec(cells) else None
        except _Capped:
            return False
        finally:
            used[:] = saved

    def find_solution(self, hopeless=None):
        """
        A solution of a solvable puzzle. The search time of backtracking has a heavy tail, so we
        give up early and restart in another random order, with a growing node limit.
        """
        rng, cap = random.Random(1), 3 * len(self.empty) + 20
        while hopeless is None or cap < hopeless:
            grid = self.solve(cap, rng=rng)
            if grid is not False:
                return grid
            cap = cap * 5 // 4
        return None


def find_dead_pairs(solver, solution, reachable, taboo, node_cap=60, limit=120):
    """
    All (cell, value) pairs that are legal, not yet taboo, and make the puzzle unsolvable.
    Every solution found on the way proves its own values playable, which saves most solves.
    """
    alive = [1 << v for v in solution]
    dead = []
    for c in bits(reachable):
        for v in solver.candidates(c):
            if alive[c] >> v & 1 or (c, v) in taboo:
                continue
            grid = solver.solve(node_cap, fixed=(c, v), hint=solution)
            if grid is None:
                dead.append((c, v))
                if len(dead) >= limit:
                    return dead
            elif grid:
                for d in solver.empty:
                    alive[d] |= 1 << grid[d]
    return dead
