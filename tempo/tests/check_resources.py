"""Threads, memory and time to the first proposal inside the real runner setup (forked process)."""
import sys, os, time, multiprocessing as mp, random
sys.path.insert(0, os.getcwd())
from competitive_sudoku.sudoku import parse_game_state
from team09_tempo.sudokuai import SudokuAI
from team09_tempo.solver import Solver
from team09_tempo.board import geometry
def rd(pid):
    d = dict(l.split(':', 1) for l in open(f'/proc/{pid}/status')); return int(d['Threads']), int(d['VmRSS'].split()[0]) // 1024
if __name__ == '__main__':
    mp.set_start_method('fork'); T = float(sys.argv[1]); r = random.Random(1)
    for plies in (0, 20, 36, 60):
        gs = parse_game_state(open('boards/empty-3x3.txt').read(), 'rows'); sol = Solver(geometry(3, 3), [0] * 81).find_solution()
        for _ in range(plies):
            if not gs.player_squares(): break
            i, j = r.choice(gs.player_squares()); gs.board.put((i, j), sol[9*i+j]); gs.occupied_squares().append((i, j)); gs.current_player = 3 - gs.current_player
        with mp.Manager() as m:
            ai = SudokuAI(); ai.lock = mp.Lock(); ai.best_move = m.list([0, 0, 0]); p = mp.Process(target=ai.compute_best_move, args=(gs,)); t = time.time(); p.start()
            while ai.best_move[2] == 0: pass
            first = time.time() - t; time.sleep(max(0, T - first - .02)); alive = p.is_alive(); info = rd(p.pid) if alive else None; p.terminate(); p.join()
            print(f'plies {plies}: first proposal {first*1e3:.0f} ms, at {T}s:', f'threads {info[0]}, memory {info[1]} MB' if info else 'already finished', '| exit', p.exitcode)
