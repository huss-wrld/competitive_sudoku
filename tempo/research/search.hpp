// Search on top of the value network: MCTS (PUCT, values instead of random playouts)
// and an exact endgame solver. Passes are tracked as a set of "dead pairs" (cell, value).
#pragma once
#include "net.hpp"
#include <unordered_map>
struct PairTab { int n = 0; u128 kill[81], near_[81]; u128 cellmask[128]; int cell[128], val[128]; };
struct SS { State s; u128 D, P[2]; };
static void make_root(const Game &g, PairTab &t, SS &r) {
    t.n = 0; r.s = g.s; r.D = 0; r.P[0] = r.P[1] = 0; memset(t.kill, 0, sizeof t.kill); memset(t.near_, 0, sizeof t.near_);
    u128 reach = g.s.mv(0) | g.s.mv(1);
    for (int far = 0; far < 2; far++) for (int v = 1; v <= 9; v++) for (u128 m = g.d.dead[v] & g.s.E & (far ? ~reach : reach); m && t.n < 128; m &= m - 1) {
        int c = lsb(m), i = t.n++; t.cell[i] = c; t.val[i] = v; r.D |= bit(i);
        for (int p = 0; p < 2; p++) if (g.s.R[p] & bit(c)) r.P[p] |= bit(i);
    }
    for (int i = 0; i < t.n; i++) {
        int c = t.cell[i]; t.kill[c] |= bit(i);
        for (u128 m = T.peers[c]; m; m &= m - 1) { int d = lsb(m); if (g.d.sol[d] == t.val[i]) t.kill[d] |= bit(i); }
        for (u128 m = T.nbr[c]; m; m &= m - 1) t.near_[lsb(m)] |= bit(i);
    }
}
static inline void splay(SS &x, const PairTab &t, int c) { int p = x.s.stm; x.s.play(c); x.D &= ~t.kill[c]; x.P[p] |= t.near_[c]; }
static inline bool spass(SS &x) {
    int p = x.s.stm; u128 m = x.D & x.P[p]; if (!m) return false; u128 b = m & x.P[p ^ 1]; if (!b) b = m;
    x.D &= ~(b & -b); x.s.stm ^= 1; return true;
}
static inline Stock sstock(const SS &x) { u128 a = x.D & x.P[x.s.stm], b = x.D & x.P[x.s.stm ^ 1]; return {pc(a), pc(b), pc(a & b)}; }
static inline float svalue(Fast &F, SS x, int c) {     // value for the player to move in x
    bool m0 = x.s.mv(0) != 0, m1 = x.s.mv(1) != 0; if (!m0 && !m1) return zval(x.s.stm ? -x.s.diff : x.s.diff);
    if (!(x.s.stm ? m1 : m0)) { x.s.stm ^= 1; Fast g(F.n); memcpy(g.cnt, F.cnt, 27); Masks m; g.masks(x.s, sstock(x), c, m); return -g.eval(m); }
    Masks m; F.masks(x.s, sstock(x), c, m); return F.eval(m);
}
struct Exact {      // negamax on the final score difference, transposition table
    struct K { u64 a, b, c, d; bool operator==(const K &o) const { return a == o.a && b == o.b && c == o.c && d == o.d; } };
    struct Hh { size_t operator()(const K &k) const { u64 h = k.a * 0x9E3779B97F4A7C15ull; h = (h ^ (h >> 29)) + k.b; h *= 0xBF58476D1CE4E5B9ull; h = (h ^ (h >> 32)) + k.c; h *= 0x94D049BB133111EBull; h = (h ^ (h >> 31)) + k.d; return h * 0x9E3779B97F4A7C15ull; } };
    std::unordered_map<K, std::pair<int8_t, int8_t>, Hh> tt; const PairTab &t; long nodes = 0, cap = 1L << 60;
    Exact(const PairTab &t_) : t(t_) {}
    // future points difference for the player to move, bounds alpha..beta
    int go(const SS &x, int al, int be) {
        if (++nodes > cap) return 0;
        const State &s = x.s; u128 m = s.mv(s.stm);
        if (!m) { if (!s.mv(s.stm ^ 1)) return 0; SS y = x; y.s.stm ^= 1; return -go(y, -be, -al); }
        u128 ma = m, mb = s.mv(s.stm ^ 1), pa = x.D & x.P[s.stm], pb = x.D & x.P[s.stm ^ 1];
        K k{(u64)s.E ^ ((u64)(ma >> 64) << 40), (u64)(s.E >> 64) ^ (u64)ma << 17 ^ (u64)ma >> 47, (u64)mb ^ ((u64)(mb >> 64) << 45), ((u64)pa * 31 + (u64)(pa >> 64)) * 1000003 ^ ((u64)pb * 17 + (u64)(pb >> 64)) ^ (u64)(x.D) * 7};
        k.d = k.d * 2 + s.stm;
        int lo = -100, hi = 100; auto it = tt.find(k);
        if (it != tt.end()) { lo = it->second.first; hi = it->second.second; if (lo >= be) return lo; if (hi <= al) return hi; if (lo == hi) return lo; }
        int a0 = al, best = -100; int cs[82], sc[82], n = 0;
        for (; m; m &= m - 1) { int c = lsb(m); int g = s.gain(c), z = 0; for (int i = 0; i < 3; i++) z += pc(s.E & T.cellreg[c][i]) == 2; cs[n] = c; sc[n++] = g * 10 - z * 3; }
        if (pa) { cs[n] = 81; sc[n++] = -1; }
        for (int i = 0; i < n; i++) {
            int b = i; for (int j = i + 1; j < n; j++) if (sc[j] > sc[b]) b = j; std::swap(sc[i], sc[b]); std::swap(cs[i], cs[b]);
            SS y = x; int g = 0; if (cs[i] == 81) spass(y); else { g = s.gain(cs[i]); splay(y, t, cs[i]); }
            int v = g - go(y, g - be, g - al); if (nodes > cap) return 0;
            if (v > best) best = v; if (v > al) al = v; if (al >= be) break;
        }
        if (best <= a0) hi = std::min(hi, best); else if (best >= be) lo = std::max(lo, best); else lo = hi = best;
        tt[k] = {(int8_t)lo, (int8_t)hi}; return best;
    }
};
struct Cfg { int sims = 1000; float c = 1.0f, tau = 0.15f; int exact = 0; long excap = 20000; bool pass = true; float mm = 0; int batch = 1; float fpu = 0; };
struct Mcts {
    struct Edge { short mv; float p, v0; int n; float w; int ch; float mmv; };
    struct Node { SS x; std::vector<Edge> e; int n = 0; bool flip = false; float best; };
    std::vector<Node> nd; const Net &net; PairTab t; Cfg cf;
    Mcts(const Net &n, const Cfg &c) : net(n), cf(c) {}
    int expand(const SS &x) {
        nd.emplace_back(); int id = nd.size() - 1; Node &q = nd[id]; q.x = x; Fast F(net); F.counts(x.s); float mx = -9;
        for (u128 m = x.s.mv(x.s.stm); m; m &= m - 1) { int c = lsb(m); SS y = x; splay(y, t, c); float v = -svalue(F, y, c); q.e.push_back({(short)c, 0, v, 0, 0, -1, v}); mx = std::max(mx, v); }
        if (cf.pass) { SS y = x; if (spass(y)) { float v = -svalue(F, y, -1); q.e.push_back({81, 0, v, 0, 0, -1, v}); mx = std::max(mx, v); } }
        float z = 0; for (auto &e : q.e) z += e.p = std::exp((e.v0 - mx) / cf.tau); for (auto &e : q.e) e.p /= z;
        q.best = mx; return id;
    }
    // returns value for the player to move at node id
    float sim(int id) {
        Node *q = &nd[id]; float sq = std::sqrt((float)q->n + 1); int b = 0; float bs = -1e9;
        for (size_t i = 0; i < q->e.size(); i++) { Edge &e = q->e[i]; float Q = (e.v0 + e.w) / (1 + e.n); if (cf.mm > 0) Q = (1 - cf.mm) * Q + cf.mm * e.mmv; float u = Q + cf.c * e.p * sq / (1 + e.n); if (u > bs) { bs = u; b = i; } }
        SS y = q->x; int mv = q->e[b].mv; int me = y.s.stm; if (mv == 81) spass(y); else splay(y, t, mv);
        float v; bool over = !(y.s.mv(0) | y.s.mv(1));
        if (over) v = zval(me ? -y.s.diff : y.s.diff), nd[id].e[b].mmv = v;
        else {
            if (!y.s.mv(y.s.stm)) y.s.stm ^= 1; float sg = y.s.stm == me ? 1 : -1; int ch = nd[id].e[b].ch;
            if (ch < 0) { ch = expand(y); nd[id].e[b].ch = ch; v = sg * nd[ch].best; } else v = sg * sim(ch);
            nd[id].e[b].mmv = sg * nd[ch].best;
        }
        Node &r = nd[id]; r.n++; r.e[b].n++; r.e[b].w += v;
        if (cf.mm > 0) { float m = -9; for (auto &e : r.e) m = std::max(m, e.mmv); r.best = m; }
        return v;
    }
    int run(const Game &g, float *val = nullptr) {
        nd.clear(); SS r; make_root(g, t, r); if (!cf.pass) r.D = 0;
        int e = pc(r.s.E);
        if (cf.exact && e <= cf.exact) {
            Exact X(t); X.cap = cf.excap; int al = -100, best = -1; int d0 = r.s.stm ? -r.s.diff : r.s.diff; int bv = -1000;
            std::vector<std::pair<int, int>> ms; for (u128 m = r.s.mv(r.s.stm); m; m &= m - 1) ms.push_back({-r.s.gain(lsb(m)), lsb(m)}); std::sort(ms.begin(), ms.end()); if (r.D & r.P[r.s.stm]) ms.push_back({0, 81});
            for (auto &[_, c] : ms) { SS y = r; int gg = 0; if (c == 81) spass(y); else { gg = r.s.gain(c); splay(y, t, c); } int v = gg - X.go(y, -100, gg - al); if (X.nodes > X.cap) { best = -1; break; } if (v > bv) { bv = v; best = c; al = std::max(al, v); } }
            if (best >= 0) { if (val) *val = zval(d0 + bv); return best; }
        }
        expand(r); for (int i = 0; i < cf.sims; i++) sim(0);
        int b = 0; for (size_t i = 0; i < nd[0].e.size(); i++) { auto &a = nd[0].e[i], &z = nd[0].e[b]; if (a.n > z.n || (a.n == z.n && a.v0 > z.v0)) b = i; }
        if (val) *val = (nd[0].e[b].v0 + nd[0].e[b].w) / (1 + nd[0].e[b].n);
        return nd[0].e[b].mv;
    }
};
