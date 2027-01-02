"""Paired matches through the official simulate_game(): same random opening, both colours.
usage: match.py playerA playerB pairs time processes [opening plies]"""
import os, sys, io, random, importlib, contextlib, multiprocessing as mp, math, json, time
sys.path.insert(0, os.getcwd())          # run from the repository root
def one(job):
    a, b, seed, side, t, plies = job
    import simulate_game as sg
    from competitive_sudoku.sudoku import parse_game_state, Move
    gs = parse_game_state(open('boards/empty-3x3.txt').read(), 'rows')
    r = random.Random(seed)
    # random solved grid by shuffling a pattern
    rows = [g * 3 + i for g in r.sample(range(3), 3) for i in r.sample(range(3), 3)]
    cols = [g * 3 + i for g in r.sample(range(3), 3) for i in r.sample(range(3), 3)]
    nums = r.sample(range(1, 10), 9)
    grid = [[nums[(3 * (i % 3) + i // 3 + j) % 9] for j in cols] for i in rows]
    for _ in range(plies):
        i, j = r.choice(gs.player_squares()); gs.board.put((i, j), grid[i][j]); gs.moves.append(Move((i, j), grid[i][j])); gs.occupied_squares().append((i, j)); gs.current_player = 3 - gs.current_player
    names = (a, b) if side == 0 else (b, a); ps = []
    for k, n in enumerate(names):
        p = importlib.import_module(n + '.sudokuai').SudokuAI(); p.player_number = k + 1; p.solve_sudoku_path = 'bin/solve_sudoku'; ps.append(p)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        res = sg.simulate_game(gs, ps[0], ps[1], calculation_time=t, verbose=False, playmode='rows')
    msg = [l for l in out.getvalue().splitlines() if 'Error' in l or 'No move' in l]
    d = gs.scores[0] - gs.scores[1]; passes = [0, 0]
    return dict(seed=seed, side=side, score=res[side], diff=d if side == 0 else -d, err=msg, taboos=len(gs.taboo_moves))
class NoDaemon(mp.Process):
    daemon = property(lambda s: False, lambda s, v: None)
class Ctx(type(mp.get_context('fork'))): Process = NoDaemon
if __name__ == '__main__':
    import multiprocessing.pool
    a, b, pairs, t, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]); plies = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    jobs = [(a, b, 100 + i, s, t, plies) for i in range(pairs) for s in (0, 1)]; t0 = time.time()
    with multiprocessing.pool.Pool(procs, context=Ctx(), maxtasksperchild=1) as pool: rs = list(pool.imap_unordered(one, jobs, chunksize=1))
    n = len(rs); w = sum(r['score'] == 1 for r in rs); dr = sum(r['score'] == .5 for r in rs); l = n - w - dr
    p = (w + dr / 2) / n; z = 1.96; c = (p + z*z/(2*n)) / (1 + z*z/n); h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    err = [e for r in rs for e in r['err']]
    print(f"{a} vs {b} @ {t}s: {w}W {dr}D {l}L  score {p:.3f} [{c-h:.2f}, {c+h:.2f}]  mean margin {sum(r['diff'] for r in rs)/n:+.1f}  taboos/game {sum(r['taboos'] for r in rs)/n:.1f}  errors {err[:3]}  ({time.time()-t0:.0f}s)")
    json.dump(rs, open(f"result_{a}_{b}_{t}_open{plies}.json", 'w'))
