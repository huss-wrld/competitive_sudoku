// arena netA "k=v,k=v" netB "k=v" games threads  -> score of A with 95% interval
#define NOMAIN
#include "train.cpp"
#include "search.hpp"
static Cfg parse(std::string s) {
    Cfg c; size_t i = 0;
    while (i < s.size()) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size(); std::string t = s.substr(i, j - i); i = j + 1; size_t q = t.find('='); if (q == std::string::npos) continue; std::string k = t.substr(0, q); double v = atof(t.c_str() + q + 1);
        if (k == "sims") c.sims = v; else if (k == "c") c.c = v; else if (k == "tau") c.tau = v; else if (k == "exact") c.exact = v; else if (k == "excap") c.excap = v; else if (k == "pass") c.pass = v; else if (k == "mm") c.mm = v; }
    return c;
}
int main(int ac, char **av) {
    Net *A = new Net, *B = new Net; if (!A->load(av[1]) || !B->load(av[3])) return 1; Cfg ca = parse(av[2]), cb = parse(av[4]); int n = atoi(av[5]), th = atoi(av[6]);
    std::atomic<int> nx{0}; std::mutex m; double s1 = 0, s2 = 0, dsum = 0, ps[2] = {0, 0}; std::vector<std::thread> ts;
    for (int t = 0; t < th; t++) ts.emplace_back([&] { int i; while ((i = nx++) < n / 2) { double pr = 0, dd = 0; int pp[2] = {0, 0};
        for (int sd = 0; sd < 2; sd++) { Rng r(1000 + i); Game g; g.init(r); for (int k = 0; k < 2; k++) step(g, randmove(g, r));
            while (!g.over()) { bool a = g.s.stm == sd; Mcts M(a ? *A : *B, a ? ca : cb); int c = M.run(g); if (c == 81) pp[a ? 0 : 1]++; step(g, c); }
            int d = sd ? -g.s.diff : g.s.diff; pr += d > 0 ? 1 : d == 0 ? .5 : 0; dd += d; }
        std::lock_guard<std::mutex> l(m); pr /= 2; s1 += pr; s2 += pr * pr; dsum += dd; ps[0] += pp[0]; ps[1] += pp[1]; } });
    for (auto &t : ts) t.join(); int p = n / 2; double mu = s1 / p, sd = std::sqrt(std::max(0., s2 / p - mu * mu) / p);
    printf("A %s vs B %s: %.3f +- %.3f  margin %.1f  passes %.1f/%.1f\n", av[2], av[4], mu, 1.96 * sd, dsum / n, ps[0] / n, ps[1] / n);
}
