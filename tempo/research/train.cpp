// TD(lambda) self-play training of the value network, after Tesauro (1995).
// usage: train out.bin seconds threads [init.bin] [lr] [lambda] [eps]
#include "net.hpp"
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
using Clock = std::chrono::steady_clock;
static Net net, M, Vv; static std::mutex mu; static std::atomic<long> games{0}, steps{0}; static double lossSum = 0; static long lossN = 0;
static float LR = 1e-3, LAM = 0.7, EPS = 0.05; static bool ALLOWPASS = true;
static void adam(Net &g, int n) {
    std::lock_guard<std::mutex> l(mu); long t = ++steps;
    float *w = (float *)&net, *m = (float *)&M, *v = (float *)&Vv, *d = (float *)&g;
    float c1 = 1 - std::pow(0.9f, (float)std::min(t, 10000L)), c2 = 1 - std::pow(0.999f, (float)std::min(t, 100000L)), lr = LR;
    for (int i = 0; i < NPAR; i++) { float x = d[i] / n; m[i] = 0.9f * m[i] + 0.1f * x; v[i] = 0.999f * v[i] + 0.001f * x * x; w[i] -= lr * (m[i] / c1) / (std::sqrt(v[i] / c2) + 1e-6f); }
}
// 1-ply: pick the afterstate that is best for the mover. returns cell, or 81 for a pass
int choose(const Net &n, const Game &g, float &bestv, bool allowpass) {
    int best = -1; bestv = -9; u128 dd[10]; Fast F(n); F.counts(g.s);
    for (u128 m = g.mv(g.s.stm); m; m &= m - 1) {
        int c = lsb(m); State t = g.s; t.play(c); dead_after(g.d, c, t.E, dd);
        float v = -F.value(t, dd, c); if (v > bestv) { bestv = v; best = c; }
    }
    if (allowpass && pc(g.s.E) <= 55) {
        Digits *d = const_cast<Digits *>(&g.d); u128 sv[10]; memcpy(sv, d->dead, sizeof sv); u128 tb[10]; memcpy(tb, d->tab, sizeof tb);
        if (d->use(g.mv(g.s.stm), g.mv(g.s.stm ^ 1))) {
            State t = g.s; t.stm ^= 1; float v = -F.value(t, d->dead, -1);
            memcpy(d->dead, sv, sizeof sv); memcpy(d->tab, tb, sizeof tb);
            if (v > bestv) { bestv = v; best = 81; }
        }
    }
    return best;
}
void step(Game &g, int c) {
    if (c == 81) { g.d.use(g.mv(g.s.stm), g.mv(g.s.stm ^ 1)); g.passes[g.s.stm]++; g.s.stm ^= 1; }
    else { g.s.play(c); g.d.place(c, g.s.E); }
    g.fix();
}
int randmove(const Game &g, Rng &r) { u128 m = g.mv(g.s.stm); int k = r() % pc(m); while (k--) m &= m - 1; return lsb(m); }
void worker(int id, double secs, Clock::time_point t0, u64 seed) {
    Rng rng(seed + id * 7919); Net *loc = new Net, *gr = new Net; std::uniform_real_distribution<float> U(0, 1);
    std::vector<Feat> F(200); std::vector<float> best(200), val(200), sg(200);
    while (std::chrono::duration<double>(Clock::now() - t0).count() < secs) {
        *loc = net; memset((void *)gr, 0, sizeof(Net)); int cnt = 0; double ls = 0;
        for (int b = 0; b < 4; b++) {
            Game g; g.init(rng); int k = rng() % 9; for (int i = 0; i < k && !g.over(); i++) step(g, randmove(g, rng));
            int n = 0; std::vector<char> ex;
            while (!g.over() && n < 199) {
                feats(g.s, stock_of(g.s, g.d.dead), F[n]); sg[n] = g.s.stm ? -1 : 1;
                float bv; int c = choose(*loc, g, bv, ALLOWPASS); best[n] = bv * sg[n];
                bool e = U(rng) < EPS; if (e) { if (ALLOWPASS && rng() % 6 == 0 && stock_of(g.s, g.d.dead).me) c = 81; else c = randmove(g, rng); }
                ex.push_back(e); step(g, c); n++;
            }
            float G = zval(g.s.diff);
            for (int t = n - 1; t >= 0; t--) {
                if (ex[t]) G = best[t];                       // off-policy move: cut the trace
                else if (t < n - 1) G = (1 - LAM) * best[t] + LAM * G;
                ls += loc->back(F[t], G * sg[t], *gr); cnt++;
            }
            games++;
        }
        adam(*gr, cnt); { std::lock_guard<std::mutex> l(mu); lossSum += ls; lossN += cnt; }
    }
    delete loc; delete gr;
}
static int heur(const Game &g, Rng &r) {        // scoring move, else do not open a region
    int best = -1; float bs = -1e9;
    for (u128 m = g.mv(g.s.stm); m; m &= m - 1) {
        int c = lsb(m); float v = 2 * g.s.gain(c) + (r() % 1000) * 1e-4f;
        for (int i = 0; i < 3; i++) if (pc(g.s.E & T.cellreg[c][i]) == 2) v -= 1;
        if (v > bs) { bs = v; best = c; }
    }
    return best;
}
// score of net A versus: B net (or heuristic when B is null)
double match(const Net &A, bool pa, const Net *B, bool pb, int n, u64 seed, double *pas = nullptr) {
    double sc = 0, ps = 0;
    for (int i = 0; i < n; i++) {
        Rng rng(seed + i / 2); Game g; g.init(rng); int me = i & 1;
        for (int k = 0; k < 4; k++) step(g, randmove(g, rng));     // paired random openings
        while (!g.over()) { float bv; int c = g.s.stm == me ? choose(A, g, bv, pa) : B ? choose(*B, g, bv, pb) : heur(g, rng); step(g, c); }
        int d = me ? -g.s.diff : g.s.diff; sc += d > 0 ? 1 : d == 0 ? 0.5 : 0; ps += g.passes[me];
    }
    if (pas) *pas = ps / n; return sc / n;
}
#ifndef NOMAIN
int main(int ac, char **av) {
    std::string out = av[1]; double secs = atof(av[2]); int th = atoi(av[3]);
    net.init(42); if (ac > 4 && av[4][0] != '-') net.load(av[4]);
    if (ac > 5) LR = atof(av[5]); if (ac > 6) LAM = atof(av[6]); if (ac > 7) EPS = atof(av[7]);
    memset((void *)&M, 0, sizeof M); memset((void *)&Vv, 0, sizeof Vv);
    auto t0 = Clock::now(); std::vector<std::thread> ts; u64 seed = std::random_device{}(); float lr0 = LR;
    for (int i = 0; i < th; i++) ts.emplace_back(worker, i, secs, t0, seed);
    Net *prev = new Net; *prev = net; int r = 0; double ev = secs / 12;
    while (true) {
        std::this_thread::sleep_for(std::chrono::duration<double>(ev));
        double el = std::chrono::duration<double>(Clock::now() - t0).count(); LR = lr0 * std::max(0.05, 1 - el / secs);
        double l; { std::lock_guard<std::mutex> q(mu); l = lossSum / std::max(1L, lossN); lossSum = 0; lossN = 0; }
        Net cur = net; double pp;
        double h = match(cur, true, nullptr, false, 400, 1), p = match(cur, true, prev, true, 400, 77, &pp), np = match(cur, true, &cur, false, 400, 99);
        printf("%5.0fs games %ld loss %.4f | vs heuristic %.3f | vs previous %.3f | passes/game %.1f | self vs self-without-passes %.3f\n", el, games.load(), l, h, p, pp, np); fflush(stdout);
        *prev = cur; cur.save(out); if (el >= secs || ++r > 40) break;
    }
    for (auto &t : ts) t.join(); net.save(out);
}
#endif
