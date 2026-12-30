// Self-play where every move is chosen by the tree search (expert iteration); the root value is the target.
// usage: exit out.bin seconds threads init.bin lr lambda eps sims
#define NOMAIN
#include "train.cpp"
#include "search.hpp"
static Cfg C;
void worker2(int id, double secs, Clock::time_point t0, u64 seed) {
    Rng rng(seed + id * 104729); Net *loc = new Net, *gr = new Net; std::uniform_real_distribution<float> U(0, 1);
    std::vector<Feat> F(220); std::vector<float> best(220), sg(220);
    while (std::chrono::duration<double>(Clock::now() - t0).count() < secs) {
        *loc = net; memset((void *)gr, 0, sizeof(Net)); int cnt = 0; double ls = 0;
        for (int b = 0; b < 2; b++) {
            Game g; g.init(rng); int k = rng() % 12; for (int i = 0; i < k && !g.over(); i++) step(g, randmove(g, rng));
            int n = 0; std::vector<char> ex; Mcts M(*loc, C);
            while (!g.over() && n < 219) {
                feats(g.s, stock_of(g.s, g.d.dead), F[n]); sg[n] = g.s.stm ? -1 : 1;
                float bv; int c = M.run(g, &bv); best[n] = bv * sg[n];
                bool e = U(rng) < EPS; if (e) { if (rng() % 6 == 0 && stock_of(g.s, g.d.dead).me) c = 81; else c = randmove(g, rng); }
                ex.push_back(e); step(g, c); n++;
            }
            float G = zval(g.s.diff);
            for (int t = n - 1; t >= 0; t--) {
                if (ex[t]) G = best[t]; else if (t < n - 1) G = (1 - LAM) * best[t] + LAM * G;
                ls += loc->back(F[t], G * sg[t], *gr); cnt++;
            }
            games++;
        }
        adam(*gr, cnt); { std::lock_guard<std::mutex> l(mu); lossSum += ls; lossN += cnt; }
    }
}
int main(int ac, char **av) {
    std::string out = av[1]; double secs = atof(av[2]); int th = atoi(av[3]); if (!net.load(av[4])) return 1;
    LR = atof(av[5]); LAM = atof(av[6]); EPS = atof(av[7]); C.sims = atoi(av[8]); C.mm = 0.5; C.exact = 10; C.excap = 3000;
    memset((void *)&M, 0, sizeof M); memset((void *)&Vv, 0, sizeof Vv); Net *st = new Net; *st = net;
    auto t0 = Clock::now(); std::vector<std::thread> ts; u64 seed = std::random_device{}(); float lr0 = LR;
    for (int i = 0; i < th; i++) ts.emplace_back(worker2, i, secs, t0, seed);
    while (true) {
        std::this_thread::sleep_for(std::chrono::duration<double>(secs / 8)); double el = std::chrono::duration<double>(Clock::now() - t0).count(); LR = lr0 * std::max(0.05, 1 - el / secs);
        double l; { std::lock_guard<std::mutex> q(mu); l = lossSum / std::max(1L, lossN); lossSum = 0; lossN = 0; }
        Net cur = net; printf("%5.0fs games %ld loss %.4f | 1-ply vs start %.3f\n", el, games.load(), l, match(cur, true, st, true, 1000, 5)); fflush(stdout); cur.save(out); if (el >= secs) break;
    }
    for (auto &t : ts) t.join(); net.save(out);
}
