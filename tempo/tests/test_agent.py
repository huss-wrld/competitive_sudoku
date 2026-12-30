"""Rule and robustness tests. Run from the repository root: python tempo/tests/test_agent.py"""
import itertools, os, random, sys, time
sys.path.insert(0, os.getcwd())
from competitive_sudoku.sudoku import parse_game_state, TabooMove, Move
from competitive_sudoku.execute import solve_sudoku
from team09_tempo.sudokuai import SudokuAI
from team09_tempo.board import geometry
from team09_tempo.solver import Solver

def oracle(gs, mv, sq):
    opt = f'--move "{gs.board.square2index(mv.square)} {mv.value}"'
    if sq is not None: opt += ' --allowed="%s"' % ' '.join(str(gs.board.square2index(s)) for s in sq)
    return solve_sudoku('bin/solve_sudoku', str(gs.board), opt)

def playout(board, mode, seed, sims):
    """Tempo against a random legal player. EVERY proposal must be legal, not only the last one."""
    r = random.Random(seed); gs = parse_game_state(open(f'boards/{board}.txt').read(), mode); n = 0; passes = 0; first = 0; finished = set()
    geo = geometry(gs.board.m, gs.board.n)
    while 0 in gs.board.squares and len(finished) < 2:
        sq = gs.player_squares() if mode != 'classic' else None
        if sq == []: finished.add(gs.current_player); gs.current_player = 3 - gs.current_player; continue
        cells = sq if sq is not None else [gs.board.index2square(c) for c, v in enumerate(gs.board.squares) if not v]
        taboo = {(m.square, m.value) for m in gs.taboo_moves}
        solver = Solver(geo, list(gs.board.squares))
        if gs.current_player == 1 + seed % 2:
            ai = SudokuAI(); ai.max_sims = sims; out = []; t0 = time.time()
            ai.propose_move = lambda m: out.append((m, time.time() - t0))
            before = (list(gs.board.squares), list(gs.scores), gs.current_player, len(gs.taboo_moves))
            ai.compute_best_move(gs)
            assert before == (list(gs.board.squares), list(gs.scores), gs.current_player, len(gs.taboo_moves)), 'game state changed'
            assert out, 'no move'; first = max(first, out[0][1])
            for m, _ in out:
                c = gs.board.square2index(m.square)
                assert m.square in cells and m.value in solver.candidates(c) and (m.square, m.value) not in taboo, ('illegal proposal', m)
            mv = out[-1][0]; mine = True
        else:
            opts = [(s, v) for s in cells for v in solver.candidates(gs.board.square2index(s)) if (s, v) not in taboo]; mv = Move(*r.choice(opts)); mine = False
        res = oracle(gs, mv, sq)
        assert 'Invalid' not in res and 'Illegal' not in res, (res, mv)
        if 'has no solution' in res: gs.taboo_moves.append(TabooMove(mv.square, mv.value)); passes += mine
        else:
            gs.scores[gs.current_player - 1] += int(res.split('The score is')[1].split()[0]); gs.board.put(mv.square, mv.value)
            if mode != 'classic': gs.occupied_squares().append(mv.square)
        gs.current_player = 3 - gs.current_player; n += 1
    me = seed % 2
    return n, passes, gs.scores[me] - gs.scores[1 - me], first

if __name__ == '__main__':
    small = ['empty-2x2', 'board-2x2', 'empty-2x3', 'board-2x3']
    for board, mode in itertools.product(small + ['empty-3x3'], ['rows', 'classic', 'border', 'random']):
        if board.startswith('board') and mode == 'classic': continue      # the framework cannot parse these
        big = board == 'empty-3x3'
        rs = [playout(board, mode, s, 40) for s in range(4 if big else 6)] if big else []
        if not big:
            import team09_tempo.search as S
            old = S.EndgameSearch.__init__
            def init(self, geo, cap): old(self, geo, cap); self._t = time.time() + .15
            srch = S.EndgameSearch._search
            def lim(self, *a):
                if time.time() > self._t: raise S._Stop
                return srch(self, *a)
            S.EndgameSearch.__init__, S.EndgameSearch._search = init, lim
            rs = [playout(board, mode, s, None) for s in range(6)]
            S.EndgameSearch.__init__, S.EndgameSearch._search = old, srch
        w = sum(x[2] > 0 for x in rs)
        print(f'{board:10} {mode:8} ok: {len(rs)} games, won {w}, turns {sum(x[0] for x in rs)}, deliberate passes {sum(x[1] for x in rs)}, slowest first proposal {max(x[3] for x in rs)*1e3:.1f} ms', flush=True)
