# Tempo: Hussein's A2 agent (Team 09)

Technical notes on the code. This is not report text: the A2 brief does not allow LLM help with
writing the report, so use this to understand the agent, then write the report yourselves.

## How it picks a move

1. **Legal move first** (about 1 ms of thinking), so a turn can never end without a proposal.
2. **Solve the puzzle** once and only play values from that solution. An ordinary move is then
   never rejected, and a move is just "which cell". `solver.py`: backtracking on the most
   constrained cell, with random restarts because plain backtracking sometimes stalls.
3. **Find the deliberate passes.** A legal value that makes the puzzle unsolvable is declared taboo:
   the board stays as it was and the opponent has to move. That is worth a lot when every ordinary
   move would open a row, column or block for the opponent. Slide 10 of N1 says using a property of
   the rules is fair game.
4. **Tree search guided by a neural network** until time runs out. `search.py` is Monte Carlo tree
   search (L9) with three changes: the network scores a leaf instead of a random playout, it also
   decides which moves to try first (PUCT), and a move's score is the average of its mean result
   and its minimax value (implicit minimax backups).
5. **Exact endgame.** With 14 or fewer empty cells the rest of the game is solved with alpha-beta,
   if that fits in 60,000 positions. Otherwise the tree search continues.

On boards other than 9x9 there is no network; the agent uses iterative-deepening alpha-beta with
the solver and passes.

## The network

- Input: 378 yes/no features (empty cells, each player's reach, regions with 1, 2 or 3 empty cells)
  and 20 numbers (score difference, number of passes for each player, parity, ...).
- 64 and 32 hidden units, one output: expected result for the player to move. 27,649 weights.
- Stage 1: TD(lambda) self-play as in Tesauro (Reading 2), lambda 0.7, 15.8 million games in 45 min.
- Stages 2 and 3: self-play where the tree search picks the moves (60, then 160 simulations per
  move) and its value is the training target. 730,000 and 283,000 games, 45 min each.
- Training code is C++ (`tempo/research/`), only for speed. The agent is pure Python + NumPy, single thread.

| Same search, 1,500 simulations per move | Score |
|---|---|
| stage 2 against stage 1 | 0.585 +- 0.044 |
| stage 3 against stage 2 | 0.551 +- 0.029 |

Without any search, stage 2 scored 0.400 +- 0.016 against stage 1: it got better at guiding the search
and worse at playing on its own.

## Results

Final version, official game runner, 9x9. Games come in pairs: the same 4 random opening moves,
played once from each side. Tempo never forfeited a game.

| Opponent | 0.1 s | 0.5 s | 1 s | 5 s |
|---|---|---|---|---|
| Greedy | 20-0 | 10-0 | 40-0 | 20-0 |
| Our A1 | 20-0 | 10-0 | 40-0 | 20-0 |
| Submitted A2 (28 Dec) | 19-1 | 38-2 | 39-1 | 20-0 |

| Tempo against itself with a part switched off, 0.5 s | Won | Drawn | Lost |
|---|---|---|---|
| without passes | 34 | 0 | 6 |
| without search (network only) | 35 | 1 | 4 |

The 1 s and 5 s matches ran on a desktop PC, the rest on a laptop. The submitted A2 forfeited one of
its games at 0.5 s and one at 1 s ("No move was supplied"): its solver runs before its first proposal
and sometimes stalls.

Every game Tempo lost was one where it moved second.

From the *empty* board, as the report template asks (equal starts): 20-0 against greedy and 20-0
against A1 at both 0.1 s and 0.5 s, 10-0 against each at 1 s. **Still to run from the empty board: 5 s.**
Many of those games repeat, so the table with random openings says more.

## Known weak points

- The network only knows the normal 9x9 start (top row against bottom row).
- 12x12 and 16x16: roughly even with greedy in short tests (3-1 and 1-1).
- The search treats the solution it found as fixed; the opponent may play other values.
- Dead pairs are found with a 60-node limit per value, so a few passes are missed.

## Use

Run from the root of the repository, with Python 3.10 and NumPy:

    python tempo/match.py team09_tempo greedy_player 10 0.5 5 0   # pairs, seconds, processes, opening moves
    python tempo/tests/test_agent.py                              # legality on all board types

In `tempo/results/`, `team09_vedant` is the agent submitted to Canvas on 28 Dec (not in this branch).
`team09_nopass` and `team09_nosearch` are copies of `team09_tempo` with `use_pass = False` and
`max_sims = 0` in `sudokuai.py`. `open0` means the games started from an empty board.

To submit, copy `team09_tempo` to a folder named `team09_A2` and zip it together with the `team09_A1`
folder that was submitted to Canvas. That one is a single `sudokuai.py`; the `team09_A1` in this
repository is an earlier layout with separate files. The A1 results above are against the submitted one.

## Sources to cite

- Tesauro (1995), Temporal Difference Learning and TD-Gammon (Reading 2)
- Knuth & Moore (1975), An Analysis of Alpha-Beta Pruning (Reading 1)
- Browne et al. (2012), A Survey of Monte Carlo Tree Search Methods (L9)
- Silver et al. (2018), A general reinforcement learning algorithm that masters chess, shogi, and Go
  through self-play, Science. doi:10.1126/science.aar6404 (PUCT, training from search)
- Lanctot, Winands, Pepels & Sturtevant (2014), Monte Carlo Tree Search with Heuristic Evaluations
  using Implicit Minimax Backups, IEEE CIG, 341-348. doi:10.1109/CIG.2014.6932903
- Gomes, Selman & Kautz (1998), Boosting Combinatorial Search Through Randomization, AAAI, 431-437
