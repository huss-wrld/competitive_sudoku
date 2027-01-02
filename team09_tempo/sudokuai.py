"""
team09 - Assignment 2 agent: "Tempo".

Four parts:

1. Sudoku solver (solver.py). One solution of the puzzle is computed and we only play
   values from it, so an ordinary move is never rejected by the oracle.
2. Deliberate passes. A legal value that makes the puzzle unsolvable is declared taboo by
   the oracle: we lose nothing except the turn. That is a "pass", and passing is valuable
   whenever every ordinary move would open a region for the opponent. We keep track of all
   (cell, value) pairs that still allow a pass, for both players.
3. A value network trained by temporal-difference self-play (Tesauro, 1995): network.py.
4. Monte Carlo tree search (search.py) in which the network replaces the random playouts,
   and an exact endgame search once few cells are left.

The search runs until the framework stops it; the best move so far is always proposed.
"""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_k, '1')          # the agent must be single-threaded

import competitive_sudoku.sudokuai
from competitive_sudoku.sudoku import GameState, Move

from .board import Geometry, Position, geometry, PASS
from .solver import Solver, find_dead_pairs
from .search import EndgameSearch, TreeSearch, order_moves
from . import network


class SudokuAI(competitive_sudoku.sudokuai.SudokuAI):

    def __init__(self):
        super().__init__()
        self.max_sims = None                # None: search until we are stopped
        self.use_pass = True
        self.exact_empties = 14
        self.exact_nodes = 60_000
        self.pass_empties = 55              # look for passes from this many empty cells
        self.c_puct = 1.0
        self.tau = 0.15
        self.stats = {}

    def compute_best_move(self, game_state: GameState) -> None:
        board = game_state.board
        geo = geometry(board.m, board.n)
        values = list(board.squares)
        pos = Position.from_game_state(game_state, geo)
        taboo = {(geo.N * mv.square[0] + mv.square[1], mv.value) for mv in game_state.taboo_moves}
        self._last = None
        self._geo = geo

        # 1. A legal move at once: any value that does not clash and is not taboo.
        solver = Solver(geo, values)
        cells = order_moves(pos, geo)
        for c in cells:
            v = next((v for v in solver.candidates(c) if (c, v) not in taboo), None)
            if v is not None:
                self._propose(c, v)
                break
        if not cells:
            return

        # 2. One full solution; from now on every ordinary move is safe.
        solution = solver.find_solution(hopeless=None if geo.N <= 9 else 50_000)
        if solution is None:                # very large board: play the best guess that we can verify
            for c in cells:
                for v in solver.candidates(c):
                    if (c, v) not in taboo and solver.solve(node_cap=20_000, fixed=(c, v)):
                        self._propose(c, v)
                        return
            return
        self._propose(cells[0], solution[cells[0]])

        use_net = geo.m == 3 and geo.n == 3
        if use_net:                         # best move of the network without any search
            tree = TreeSearch(pos, geo, self.c_puct, self.tau)
            self._propose(tree.best_move(), solution[tree.best_move()])

        # 3. Which passes exist?
        pairs = []
        if self.use_pass and pos.empties <= self.pass_empties * geo.N * geo.N // 81:
            pairs = find_dead_pairs(solver, solution, pos.reachable(), taboo)
            pos.set_pairs(pairs, solution)

        def propose(move):
            if move == PASS:
                self._propose(*pairs[pos.pass_pair()])
            else:
                self._propose(move, solution[move])

        # 4. Other board sizes: plain alpha-beta with iterative deepening.
        if not use_net:
            EndgameSearch(geo, None).run(pos, propose, deepen=True)
            return

        # 5. Tree search guided by the network, until time runs out. When few cells are left,
        #    the rest of the game is solved exactly as soon as a first good move is in.
        tree = TreeSearch(pos, geo, self.c_puct, self.tau)
        propose(tree.best_move())
        exact = pos.empties <= self.exact_empties
        while (self.max_sims is None or tree.sims < self.max_sims) and tree.size < 1_000_000:
            tree.run_batch()
            propose(tree.best_move())
            if exact and tree.sims >= 64:
                exact = False
                search = EndgameSearch(geo, self.exact_nodes)
                move = search.run(pos)
                if move is not None:
                    self.stats = {'exact': True, 'nodes': search.nodes}
                    propose(move)
                    return
        self.stats = {'exact': False, 'sims': tree.sims, 'value': tree.value(), 'pairs': len(pairs)}

    def _propose(self, cell, value):
        if (cell, value) != self._last:
            self._last = (cell, value)
            self.propose_move(Move((cell // self._geo.N, cell % self._geo.N), value))
