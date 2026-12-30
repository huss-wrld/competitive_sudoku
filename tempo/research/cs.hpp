// Competitive sudoku 9x9 ("rows" playmode) research engine.
// Abstraction: the values are fixed by one known solution, so a normal move is just
// "occupy cell c". Extra move: PASS = play a legal value that makes the puzzle
// unsolvable; the oracle declares it taboo and the turn goes to the opponent.
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <array>
#include <random>
#include <algorithm>
typedef unsigned __int128 u128;
typedef uint64_t u64;
static inline int pc(u128 x) { return __builtin_popcountll((u64)x) + __builtin_popcountll((u64)(x >> 64)); }
static inline int lsb(u128 x) { u64 l = (u64)x; return l ? __builtin_ctzll(l) : 64 + __builtin_ctzll((u64)(x >> 64)); }
static inline u128 bit(int c) { return (u128)1 << c; }
static const int PTS[4] = {0, 1, 3, 7};
struct Tables {
    u128 reg[27], cellreg[81][3], nbr[81], peers[81];
    int rid[81][3];
    Tables() {
        for (auto &r : reg) r = 0;
        for (int c = 0; c < 81; c++) {
            int r = c / 9, k = c % 9;
            rid[c][0] = r; rid[c][1] = 9 + k; rid[c][2] = 18 + r / 3 * 3 + k / 3;
            for (int i = 0; i < 3; i++) reg[rid[c][i]] |= bit(c);
        }
        for (int c = 0; c < 81; c++) {
            peers[c] = 0;
            for (int i = 0; i < 3; i++) { cellreg[c][i] = reg[rid[c][i]]; peers[c] |= cellreg[c][i]; }
            peers[c] &= ~bit(c);
            nbr[c] = 0;
            for (int dr = -1; dr <= 1; dr++) for (int dk = -1; dk <= 1; dk++) {
                int r = c / 9 + dr, k = c % 9 + dk;
                if ((dr || dk) && r >= 0 && r < 9 && k >= 0 && k < 9) nbr[c] |= bit(r * 9 + k);
            }
        }
    }
};
static const Tables T;
typedef std::mt19937_64 Rng;
typedef std::array<uint8_t, 81> Grid;

// Backtracking solver, most constrained cell first.
struct Solver {
    uint16_t rm[9], cm[9], bm[9]; u128 emp; Grid g; Rng *rng; const Grid *hint = nullptr; long nodes, cap = 1L << 60; bool capped;
    bool rec() {
        if (++nodes > cap) { capped = true; return false; }
        int best = -1, bk = 99, bc = 0;
        for (u128 em = emp; em; em &= em - 1) {
            int c = lsb(em);
            int m = 0x3fe & ~(rm[c / 9] | cm[c % 9] | bm[c / 27 * 3 + c % 9 / 3]);
            int k = __builtin_popcount(m);
            if (k < bk) { bk = k; best = c; bc = m; if (k <= 1) break; }
        }
        if (best < 0) return true;
        if (!bk) return false;
        int vals[9], n = 0;
        for (int m = bc; m; m &= m - 1) vals[n++] = __builtin_ctz(m);
        if (hint) { int h = (*hint)[best]; if (bc >> h & 1) for (int i = 0; i < n; i++) if (vals[i] == h) { std::swap(vals[0], vals[i]); break; } }
        if (rng) std::shuffle(vals, vals + n, *rng);
        emp &= ~bit(best); int r = best / 9, k = best % 9, b = best / 27 * 3 + best % 9 / 3;
        for (int i = 0; i < n; i++) {
            int v = vals[i]; uint16_t t = 1 << v;
            g[best] = v; rm[r] |= t; cm[k] |= t; bm[b] |= t;
            if (rec()) return true;
            if (capped) return false;
            rm[r] ^= t; cm[k] ^= t; bm[b] ^= t;
        }
        g[best] = 0; emp |= bit(best);
        return false;
    }
    bool solve(const Grid &in, Rng *rg) {
        g = in; rng = rg; nodes = 0; capped = false;
        memset(rm, 0, sizeof rm); memset(cm, 0, sizeof cm); memset(bm, 0, sizeof bm); emp = 0;
        for (int c = 0; c < 81; c++) if (!g[c]) emp |= bit(c); else {
            uint16_t t = 1 << g[c]; int b = c / 27 * 3 + c % 9 / 3;
            if ((rm[c / 9] | cm[c % 9] | bm[b]) & t) return false;
            rm[c / 9] |= t; cm[c % 9] |= t; bm[b] |= t;
        }
        return rec();
    }
};

struct State {              // the abstract game, small and copyable
    u128 E, R[2];           // empties, raw reach (start cells + neighbours of own cells)
    int stm, diff;          // player to move, score(0)-score(1)
    u128 mv(int p) const { return R[p] & E; }
    int gain(int c) const {
        u128 b = bit(c);
        return PTS[((E & T.cellreg[c][0]) == b) + ((E & T.cellreg[c][1]) == b) + ((E & T.cellreg[c][2]) == b)];
    }
    void play(int c) {
        int g = gain(c);
        diff += stm ? -g : g; R[stm] |= T.nbr[c]; E &= ~bit(c); stm ^= 1;
    }
    static State start() {
        State s; s.E = (bit(81) - 1); s.R[0] = 0x1ff; s.R[1] = (u128)0x1ff << 72; s.stm = 0; s.diff = 0; return s;
    }
};

struct Digits {             // concrete numbers: what passes are really available
    Grid board, sol; u128 V[10], dead[10], solm[10]; std::vector<Grid> wit;
    int track;              // compute passes only at or below this many empties
    void init(Rng &rng, int track_ = 60) {
        track = track_; board.fill(0); Solver s; s.solve(board, &rng); sol = s.g;
        for (int v = 1; v <= 9; v++) { V[v] = bit(81) - 1; dead[v] = 0; solm[v] = 0; }
        for (int c = 0; c < 81; c++) solm[sol[c]] |= bit(c);
        wit.clear();
    }
    void place(int c, u128 Eafter) {
        int v = sol[c]; board[c] = v; V[v] &= ~T.peers[c];
        for (int u = 1; u <= 9; u++) { V[u] &= Eafter; dead[u] &= V[u]; }
        if (pc(Eafter) <= track) refresh();
    }
    void refresh() {
        size_t k = 0;
        for (size_t i = 0; i < wit.size(); i++) {
            bool ok = true;
            for (int c = 0; c < 81 && ok; c++) if (board[c] && board[c] != wit[i][c]) ok = false;
            if (ok) { if (k != i) wit[k] = wit[i]; k++; }
        }
        wit.resize(k);
        u128 w[10]; for (int v = 1; v <= 9; v++) w[v] = solm[v];
        for (auto &g : wit) for (int c = 0; c < 81; c++) w[g[c]] |= bit(c);
        Solver s; s.cap = 400; s.hint = &sol;
        for (int v = 1; v <= 9; v++) for (u128 m = V[v] & ~w[v] & ~dead[v] & ~tab[v]; m; m &= m - 1) {
            int c = lsb(m); if (w[v] & bit(c)) continue;
            Grid g = board; g[c] = v;
            if (s.solve(g, nullptr)) { wit.push_back(s.g); for (int d = 0; d < 81; d++) w[s.g[d]] |= bit(d); }
            else if (!s.capped) dead[v] |= bit(c);
        }
    }
    u128 tab[10] = {0};
    int stock(u128 mask) const { int n = 0; for (int v = 1; v <= 9; v++) n += pc(dead[v] & mask); return n; }
    // use up one pass of a player: prefer one the opponent could also use
    bool use(u128 mine, u128 opp) {
        for (int round = 0; round < 2; round++) for (int v = 1; v <= 9; v++) {
            u128 m = dead[v] & mine & (round ? ~(u128)0 : opp);
            if (m) { int c = lsb(m); dead[v] &= ~bit(c); tab[v] |= bit(c); return true; }
        }
        return false;
    }
};
