// How many deliberate passes exist by game phase? (greedy-ish random play)
#include "cs.hpp"
#include <cstdio>
int main() {
    Rng rng(1); double sum[82] = {0}, has[82] = {0}, sh[82] = {0}; int n[82] = {0};
    for (int g = 0; g < 400; g++) {
        State s = State::start(); Digits d; d.init(rng, 60);
        while (s.E) {
            u128 m = s.mv(s.stm);
            if (!m) { s.stm ^= 1; if (!s.mv(s.stm)) break; continue; }
            int best = -1; double bs = -1e9;
            for (u128 x = m; x; x &= x - 1) {
                int c = lsb(x); double v = s.gain(c) + (rng() % 1000) * 1e-4;
                for (int i = 0; i < 3; i++) if (pc(s.E & T.cellreg[c][i]) == 2) v -= 1;
                if (v > bs) { bs = v; best = c; }
            }
            s.play(best); d.place(best, s.E);
            int e = pc(s.E), k = d.stock(s.mv(s.stm));
            sum[e] += k; has[e] += k > 0; sh[e] += d.stock(s.mv(0) & s.mv(1)); n[e]++;
        }
    }
    for (int e = 72; e > 0; e -= 3) printf("empties %2d  mean passes %.2f  P(any) %.2f  shared %.2f\n", e, sum[e] / n[e], has[e] / n[e], sh[e] / n[e]);
}
