// Value network V(s) in (-1,1) from the point of view of the player to move.
#pragma once
#include "cs.hpp"
#include <cmath>
#include <cstdio>
#include <string>
#ifndef WIDTH
#define WIDTH 64
#endif
static const int NB = 378, NS = 20, NI = NB + NS, H1 = WIDTH, H2 = 32;

struct Game {                       // state + concrete digits
    State s; Digits d; int passes[2] = {0, 0};
    void init(Rng &rng, int track = 55) { s = State::start(); d.init(rng, track); passes[0] = passes[1] = 0; }
    u128 mv(int p) const { return s.mv(p); }
    void fix() { if (!s.mv(s.stm) && s.mv(s.stm ^ 1)) s.stm ^= 1; }   // a stuck player is skipped
    bool over() const { return !(s.mv(0) | s.mv(1)); }
};
// Cheap child description used in search: which passes survive a move.
struct Stock { int me, opp, both; };
static inline Stock stock_of(const State &s, const u128 *dead) {
    u128 a = s.mv(s.stm), b = s.mv(s.stm ^ 1); Stock k{0, 0, 0};
    for (int v = 1; v <= 9; v++) if (dead[v]) { k.me += pc(dead[v] & a); k.opp += pc(dead[v] & b); k.both += pc(dead[v] & a & b); }
    return k;
}
struct Feat { short idx[330]; int n; float sc[NS]; };
static inline u128 flip(u128 x) {   // mirror rows top <-> bottom
    u128 r = 0; for (int i = 0; i < 9; i++) r |= ((x >> (9 * i)) & 0x1ff) << (9 * (8 - i)); return r;
}
static int FR[27];
static struct FRI { FRI() { for (int i = 0; i < 9; i++) { FR[i] = 8 - i; FR[9 + i] = 9 + i; FR[18 + i] = 18 + (2 - i / 3) * 3 + i % 3; } } } _fri;
static void feats(const State &s, const Stock &k, Feat &f) {
    int me = s.stm; bool fl = me == 1; f.n = 0;
    u128 a = s.mv(me), b = s.mv(me ^ 1), E = s.E;
    u128 e2 = fl ? flip(E) : E, a2 = fl ? flip(a) : a, b2 = fl ? flip(b) : b;
    for (u128 m = e2; m; m &= m - 1) f.idx[f.n++] = lsb(m);
    for (u128 m = a2; m; m &= m - 1) f.idx[f.n++] = 81 + lsb(m);
    for (u128 m = b2; m; m &= m - 1) f.idx[f.n++] = 162 + lsb(m);
    int open = 0, ga = 0, gb = 0;
    for (int r = 0; r < 27; r++) {
        u128 m = E & T.reg[r]; if (!m) continue; open++;
        int n = pc(m), q = fl ? FR[r] : r;
        if (n <= 3) f.idx[f.n++] = 243 + 27 * (n - 1) + q;
        if (n == 1) {
            int g = s.gain(lsb(m));
            if (m & a) { f.idx[f.n++] = 324 + q; ga = std::max(ga, g); }
            if (m & b) { f.idx[f.n++] = 351 + q; gb = std::max(gb, g); }
        }
    }
    float d = me ? -s.diff : s.diff; int e = pc(E), na = pc(a), nb = pc(b), sh = pc(a & b);
    float *x = f.sc;
    x[0] = std::max(-3.f, std::min(3.f, d / 10)); x[1] = std::tanh(d / 3); x[2] = d > 0; x[3] = d < 0;
    x[4] = e & 1; x[5] = e / 81.f; x[6] = std::min(k.me, 20) / 10.f; x[7] = std::min(k.opp, 20) / 10.f; x[8] = std::min(k.both, 20) / 10.f;
    x[9] = k.me == 0; x[10] = k.opp == 0; x[11] = k.me > k.opp; x[12] = k.me < k.opp; x[13] = (k.both) & 1;
    x[14] = na / 20.f; x[15] = nb / 20.f; x[16] = (na - sh) / 20.f; x[17] = (nb - sh) / 20.f; x[18] = ga / 7.f; x[19] = gb / 7.f;
    (void)open;
}
struct Net {
    alignas(32) float W1[NI][H1], b1[H1], W2[H2][H1], b2[H2], W3[H2], b3;
    void init(u64 seed) {
        Rng r(seed); std::normal_distribution<float> n(0, 1);
        for (auto &w : W1) for (float &x : w) x = n(r) * 0.08f;
        for (auto &w : W2) for (float &x : w) x = n(r) * 0.18f;
        for (float &x : W3) x = n(r) * 0.1f;
        for (float &x : b1) x = 0.1f; for (float &x : b2) x = 0.1f; b3 = 0;
    }
    float fwd(const Feat &f, float *h1 = nullptr, float *h2 = nullptr) const {
        alignas(32) float a[H1], c[H2]; memcpy(a, b1, sizeof a);
        for (int i = 0; i < f.n; i++) { const float *w = W1[f.idx[i]]; for (int j = 0; j < H1; j++) a[j] += w[j]; }
        for (int i = 0; i < NS; i++) { float x = f.sc[i]; if (x == 0) continue; const float *w = W1[NB + i]; for (int j = 0; j < H1; j++) a[j] += x * w[j]; }
        for (int j = 0; j < H1; j++) a[j] = a[j] > 0 ? a[j] : 0;
        float o = b3;
        for (int i = 0; i < H2; i++) { float t = 0; for (int j = 0; j < H1; j++) t += W2[i][j] * a[j]; t += b2[i]; c[i] = t > 0 ? t : 0; o += W3[i] * c[i]; }
        if (h1) memcpy(h1, a, sizeof a); if (h2) memcpy(h2, c, sizeof c);
        return std::tanh(o);
    }
    // accumulate gradient of 0.5*(y-t)^2
    float back(const Feat &f, float t, Net &g) const {
        alignas(32) float a[H1], c[H2], da[H1] = {0}; float y = fwd(f, a, c), e = y - t, dn = e * (1 - y * y);
        g.b3 += dn;
        for (int i = 0; i < H2; i++) if (c[i] > 0) {
            g.W3[i] += dn * c[i]; float dc = dn * W3[i]; g.b2[i] += dc;
            for (int j = 0; j < H1; j++) { g.W2[i][j] += dc * a[j]; da[j] += dc * W2[i][j]; }
        }
        for (int j = 0; j < H1; j++) { if (a[j] <= 0) da[j] = 0; g.b1[j] += da[j]; }
        for (int i = 0; i < f.n; i++) { float *w = g.W1[f.idx[i]]; for (int j = 0; j < H1; j++) w[j] += da[j]; }
        for (int i = 0; i < NS; i++) if (f.sc[i] != 0) { float *w = g.W1[NB + i], x = f.sc[i]; for (int j = 0; j < H1; j++) w[j] += x * da[j]; }
        return e * e;
    }
    void save(const std::string &p) const { FILE *f = fopen(p.c_str(), "wb"); fwrite(this, sizeof *this, 1, f); fclose(f); }
    bool load(const std::string &p) { FILE *f = fopen(p.c_str(), "rb"); if (!f) return false; bool ok = fread(this, sizeof *this, 1, f) == 1; fclose(f); return ok; }
};
static inline float zval(int diff) {      // game outcome with a small bonus for the margin
    return 0.9f * (diff > 0 ? 1 : diff < 0 ? -1 : 0) + 0.1f * std::max(-1.f, std::min(1.f, diff / 30.f));
}

// Fast evaluation of all children of one position: shared accumulator + feature differences.
struct Masks { u128 e, a, b; uint32_t r[5]; float sc[NS]; };
static inline uint32_t flipr(uint32_t m) { uint32_t o = 0; for (; m; m &= m - 1) o |= 1u << FR[__builtin_ctz(m)]; return o; }
struct Fast {
    const Net &n; bool have = false; Masks base; alignas(32) float acc[H1]; uint8_t cnt[27];
    Fast(const Net &n_) : n(n_) {}
    void counts(const State &s) { for (int r = 0; r < 27; r++) cnt[r] = pc(s.E & T.reg[r]); }   // of the parent
    // c = cell just filled relative to the parent (or -1)
    void masks(const State &s, const Stock &k, int c, Masks &m) const {
        uint8_t q[27]; memcpy(q, cnt, 27); if (c >= 0) for (int i = 0; i < 3; i++) q[T.rid[c][i]]--;
        int me = s.stm; u128 a = s.mv(me), b = s.mv(me ^ 1); m.e = s.E; m.a = a; m.b = b;
        for (auto &x : m.r) x = 0; int ga = 0, gb = 0;
        for (int r = 0; r < 27; r++) if (q[r] && q[r] <= 3) m.r[q[r] - 1] |= 1u << r;
        for (uint32_t x = m.r[0]; x; x &= x - 1) {
            int r = __builtin_ctz(x); u128 w = s.E & T.reg[r]; int c1 = lsb(w), g = PTS[(q[T.rid[c1][0]] == 1) + (q[T.rid[c1][1]] == 1) + (q[T.rid[c1][2]] == 1)];
            if (w & a) { m.r[3] |= 1u << r; ga = std::max(ga, g); }
            if (w & b) { m.r[4] |= 1u << r; gb = std::max(gb, g); }
        }
        if (me) { m.e = flip(m.e); m.a = flip(m.a); m.b = flip(m.b); for (auto &x : m.r) x = flipr(x); }
        float d = me ? -s.diff : s.diff; int e = pc(s.E), na = pc(a), nb = pc(b), sh = pc(a & b); float *x = m.sc;
        x[0] = std::max(-3.f, std::min(3.f, d / 10)); x[1] = std::tanh(d / 3); x[2] = d > 0; x[3] = d < 0;
        x[4] = e & 1; x[5] = e / 81.f; x[6] = std::min(k.me, 20) / 10.f; x[7] = std::min(k.opp, 20) / 10.f; x[8] = std::min(k.both, 20) / 10.f;
        x[9] = k.me == 0; x[10] = k.opp == 0; x[11] = k.me > k.opp; x[12] = k.me < k.opp; x[13] = (k.both) & 1;
        x[14] = na / 20.f; x[15] = nb / 20.f; x[16] = (na - sh) / 20.f; x[17] = (nb - sh) / 20.f; x[18] = ga / 7.f; x[19] = gb / 7.f;
    }
    void add(float *a, int i, float sg) const { const float *w = n.W1[i]; if (sg > 0) for (int j = 0; j < H1; j++) a[j] += w[j]; else for (int j = 0; j < H1; j++) a[j] -= w[j]; }
    void diffb(float *a, u128 o, u128 q, int off) const { for (u128 m = o & ~q; m; m &= m - 1) add(a, off + lsb(m), -1); for (u128 m = q & ~o; m; m &= m - 1) add(a, off + lsb(m), 1); }
    void diffr(float *a, uint32_t o, uint32_t q, int off) const { for (uint32_t m = o & ~q; m; m &= m - 1) add(a, off + __builtin_ctz(m), -1); for (uint32_t m = q & ~o; m; m &= m - 1) add(a, off + __builtin_ctz(m), 1); }
    float eval(const Masks &m) {
        alignas(32) float a[H1];
        if (!have) { Masks z; memset(&z, 0, sizeof z); base = z; memcpy(acc, n.b1, sizeof acc); }
        memcpy(a, acc, sizeof a);
        diffb(a, base.e, m.e, 0); diffb(a, base.a, m.a, 81); diffb(a, base.b, m.b, 162);
        for (int i = 0; i < 5; i++) diffr(a, base.r[i], m.r[i], 243 + 27 * i);
        if (!have) { have = true; base = m; memcpy(acc, a, sizeof a); }
        for (int i = 0; i < NS; i++) { float x = m.sc[i]; if (x == 0) continue; const float *w = n.W1[NB + i]; for (int j = 0; j < H1; j++) a[j] += x * w[j]; }
        for (int j = 0; j < H1; j++) a[j] = a[j] > 0 ? a[j] : 0;
        float o = n.b3;
        for (int i = 0; i < H2; i++) { float t = 0; for (int j = 0; j < H1; j++) t += n.W2[i][j] * a[j]; t += n.b2[i]; if (t > 0) o += n.W3[i] * t; }
        return std::tanh(o);
    }
    float value(State s, const u128 *dead, int c) {
        bool m0 = s.mv(0) != 0, m1 = s.mv(1) != 0; if (!m0 && !m1) return zval(s.stm ? -s.diff : s.diff);
        if (!(s.stm ? m1 : m0)) { s.stm ^= 1; Fast g(n); memcpy(g.cnt, cnt, 27); Masks m; g.masks(s, stock_of(s, dead), c, m); return -g.eval(m); }
        Masks m; masks(s, stock_of(s, dead), c, m); return eval(m);
    }
};
static const int NPAR = sizeof(Net) / sizeof(float);
static inline float term_or_net(const Net &n, State s, const u128 *dead) {   // value for s.stm
    bool m0 = s.mv(0) != 0, m1 = s.mv(1) != 0;
    if (!m0 && !m1) return zval(s.stm ? -s.diff : s.diff);
    float sg = 1;
    if (!(s.stm ? m1 : m0)) { s.stm ^= 1; sg = -1; }
    Feat f; feats(s, stock_of(s, dead), f); return sg * n.fwd(f);
}
static inline void dead_after(const Digits &d, int c, u128 E, u128 *out) {
    int v = d.sol[c]; for (int u = 1; u <= 9; u++) out[u] = d.dead[u] & E; out[v] &= ~T.peers[c];
}
