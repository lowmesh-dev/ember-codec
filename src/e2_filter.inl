// Ember voice codec. Copyright (c) 2026 LowMesh LLC.
// SPDX-License-Identifier: CC-BY-NC-4.0
// Noise filter in front of the sender (part of e2_engine.cpp, see e2_engine.h): GTCRN (Rong et al.,
// see THIRD_PARTY_NOTICES.md). Its weights come with the model file, and a fifth of the microphone's sound
// stays beside what it gives, so that it takes 14 dB at most.
//
// It works on frames of 512 samples every 256 (16 ms) in plain floats and is 256 samples behind the microphone.
//
// A channel is a row of 33 or 65 bands with zeros at both ends. The products keep 22 or 24 sums in registers, and the
// curves are read for four values at a time.

int e2Filter = 1;
int64_t e2FilterUs;

struct Mix { int R = 0, C = 0; const float *W = nullptr, *b = nullptr; };       // R outputs of C rows; W: [R / 4][C][taps][4]
struct FilterModel {
  bool ok = false;
  const int32_t *downK = nullptr, *upK = nullptr;
  const float *downW = nullptr, *upW = nullptr, *slope = nullptr, *edge = nullptr;
  Mix c0, c1[2], c2[2], c3;
  struct Unit { Mix p1, p2, zr, nx, nh, fc; const float *dw = nullptr, *db = nullptr; } b[6];
  struct Pass { Mix up[4], zr[2], nx[2], nh[2], fc[2]; const float *r[4] = {}, *ln[2] = {}; } d[2];
};
static FilterModel N;
bool e2CanFilter() { return N.ok; }
static float gTanh[2 * 513];                      // value and difference to the next one, from -8 to 8
static const int kApart[6] = {1, 2, 5, 5, 2, 1}, kFirst[6] = {0, 3, 8, 19, 30, 35};       // the units look 1, 2 or 5 frames back, twice; their rows in `past`

static void rdMix(File &f, const char *n, Mix &m, int R, int C, int taps = 1) {
  char s[40];
  m.R = R; m.C = C;
  m.W = f.f(cat(s, n, ".W"), R * C * taps); m.b = f.f(cat(s, n, ".b"), R);
}
static void dropFilter() { N = FilterModel(); }
static void loadFilter(File f) {
  if (!f.has("n.slope")) return;
  FilterModel &n = N;
  n.downK = f.i("n.down.k", 2 * 64); n.upK = f.i("n.up.k", 2 * 192); n.downW = f.f("n.down.w"); n.upW = f.f("n.up.w");
  n.slope = f.f("n.slope", 15); n.edge = f.f("n.c0.edge", 2 * 16 * 3);
  rdMix(f, "n.c0", n.c0, 16, 3, 7); rdMix(f, "n.c3", n.c3, 4, 16, 3);
  auto name = [](char *s, const char *a, int i, const char *b, int j = -1) {
    char *p = s; while (*a) *p++ = *a++;
    *p++ = (char)('0' + i); while (*b) *p++ = *b++;
    if (j >= 0) *p++ = (char)('0' + j);
    *p = 0; return s;
  };
  char s[24];
  for (int k = 0; k < 2; ++k) { rdMix(f, name(s, "n.c1.", k, ""), n.c1[k], 8, 8, 5); rdMix(f, name(s, "n.c2.", k, ""), n.c2[k], 16, 8, 3); }
  for (int k = 0; k < 6; ++k) {
    FilterModel::Unit &u = n.b[k];
    rdMix(f, name(s, "n.b", k, ".p1"), u.p1, 16, 8, 3); rdMix(f, name(s, "n.b", k, ".p2"), u.p2, 8, 16);
    u.dw = f.f(name(s, "n.b", k, ".dw"), 16 * 9); u.db = f.f(name(s, "n.b", k, ".db"), 16);
    rdMix(f, name(s, "n.b", k, ".zr"), u.zr, 32, 24); rdMix(f, name(s, "n.b", k, ".nx"), u.nx, 16, 8);
    rdMix(f, name(s, "n.b", k, ".nh"), u.nh, 16, 16); rdMix(f, name(s, "n.b", k, ".fc"), u.fc, 8, 16);
  }
  for (int k = 0; k < 2; ++k) {
    FilterModel::Pass &p = n.d[k];
    for (int j = 0; j < 4; ++j) { rdMix(f, name(s, "n.d", k, ".up", j), p.up[j], 12, 8); p.r[j] = f.f(name(s, "n.d", k, ".r", j), 12 * 4 + 4); }
    for (int j = 0; j < 2; ++j) {
      rdMix(f, name(s, "n.d", k, ".zr", j), p.zr[j], 16, 16); rdMix(f, name(s, "n.d", k, ".nx", j), p.nx[j], 8, 8); rdMix(f, name(s, "n.d", k, ".nh", j), p.nh[j], 8, 8);
      rdMix(f, name(s, "n.d", k, ".fc", j), p.fc[j], 16, 16); p.ln[j] = f.f(name(s, "n.d", k, ".ln", j), 2 * 16 * 33);
    }
  }
  for (int i = 0; i <= 512; ++i) { const double v = tanh((i - 256) / 32.0); gTanh[2 * i] = (float)v; gTanh[2 * i + 1] = (float)(tanh((i - 255) / 32.0) - v); }
  n.ok = !f.bad;
  if (n.ok) for (int i = 0; i < 15; ++i) if (!(n.slope[i] < 1.0f)) { e2Log("! model file: a slope of the noise filter the engine does not know\n"); n.ok = false; }
}

// ---------------------------------------------------------------- one recording
enum { KEPT = 16384, RA = 72, RB = 40, Z = 4, NA = 65, NB = 33 };        // sound kept (1 s); rows of 65 and 33 bands take 72 and 40 places, the first 4 are zeros
struct Filter {
  int16_t *in; float *out;                        // rings of KEPT samples, counted from the start of the recording
  int got, all, done;                             // samples put in; all there will be, once that is known; clean ones (a multiple of 256)
  int used;                                       // of these taken by the sender
  int frame, slot[6];                             // under way; where each unit's rows of this frame go
  float win[512], spec[2 * 257], carry[256];
  float even[3][RA], odd[3][RA];                  // size, real and imaginary part in 129 bands, every other one
  float e0[16][RA], e1[16][RB], u[16][RA];        // after the first two convolutions; before the last one
  float h[6][8][RB], d[16][RB], o[16][RB], g[24][RB];
  float past[38][16][RB];
  float s[6][16], m[2][16][RB];                   // memories
  float m4[4][RA];
  float *row[16], *keep[3][16];                   // the channels now, and those the way back adds
};

INL float lean(float x, float a) {                // negative values times a, which is below 1
  return x < 0 ? x * a : x;
}
template <class T> INL T *opaque(T *p) { __asm__("" : "+r"(p)); return p; }       // else the compiler prepares an address for each value
// four values through the table at x * steps / 32, times g, plus o
INL void look4(float &x0, float &x1, float &x2, float &x3, float steps, float g, float o) {
  float p0 = fma3(x0, steps, 256.0f), p1 = fma3(x1, steps, 256.0f), p2 = fma3(x2, steps, 256.0f), p3 = fma3(x3, steps, 256.0f);
  for (float *p : {&p0, &p1, &p2, &p3}) *p = !(*p >= 0) ? 0 : *p > 511.9999f ? 511.9999f : *p;
  const int i0 = (int)p0, i1 = (int)p1, i2 = (int)p2, i3 = (int)p3;
  const float f0 = (float)i0, f1 = (float)i1, f2 = (float)i2, f3 = (float)i3;
  p0 -= f0; p1 -= f1; p2 -= f2; p3 -= f3;
  const float *t0 = gTanh + 2 * i0, *t1 = gTanh + 2 * i1, *t2 = gTanh + 2 * i2, *t3 = gTanh + 2 * i3;
  p0 = fma3(p0, t0[1], t0[0]); p1 = fma3(p1, t1[1], t1[0]); p2 = fma3(p2, t2[1], t2[0]); p3 = fma3(p3, t3[1], t3[0]);
  if (o == 0.0f) { x0 = p0; x1 = p1; x2 = p2; x3 = p3; return; }
  x0 = fma3(p0, g, o); x1 = fma3(p1, g, o); x2 = fma3(p2, g, o); x3 = fma3(p3, g, o);
}
INL void tanh4(float &a, float &b, float &c, float &d) { look4(a, b, c, d, 32.0f, 1.0f, 0.0f); }
INL void sigm4(float &a, float &b, float &c, float &d) { look4(a, b, c, d, 16.0f, 0.5f, 0.5f); }

// Products: out[o][f] = b[o] + every row c, tap t: w * in[c][f + t], for f = 0 .. n - 1.
#define ALL _Pragma("GCC unroll 16")
// one tap: B bands of 4 outputs
template <int B> INL void mix1Tile(const Mix &m, const float *W, const float *bias, const float *const *in, float *const *out, int f) {
  float a[B], b[B], c[B], d[B];
  { const float p = bias[0], q = bias[1], r = bias[2], s = bias[3]; ALL for (int i = 0; i < B; ++i) { a[i] = p; b[i] = q; c[i] = r; d[i] = s; } }
  for (const float *const *end = in + m.C; in < end; ++in, W += 4) {
    const float p = W[0], q = W[1], r = W[2], s = W[3], *x = opaque(*in + f);
    ALL for (int i = 0; i < B; ++i) { const float v = x[i]; a[i] = fma3(p, v, a[i]); b[i] = fma3(q, v, b[i]); c[i] = fma3(r, v, c[i]); d[i] = fma3(s, v, d[i]); }
  }
  float *y0 = out[0] + f, *y1 = out[1] + f, *y2 = out[2] + f, *y3 = out[3] + f;
  ALL for (int i = 0; i < B; ++i) y0[i] = a[i];
  ALL for (int i = 0; i < B; ++i) y1[i] = b[i];
  ALL for (int i = 0; i < B; ++i) y2[i] = c[i];
  ALL for (int i = 0; i < B; ++i) y3[i] = d[i];
}
static void __attribute__((noinline)) mix1(const Mix &m, const float *const *in, float *const *out) {      // 33 bands
  for (int o = 0; o < m.R; o += 4) {
    const float *W = m.W + o * m.C;
    for (int f = 0; f < 30; f += 6) mix1Tile<6>(m, W, m.b + o, in, out + o, f);
    mix1Tile<3>(m, W, m.b + o, in, out + o, 30);
  }
  e2Macs += (double)m.R * m.C * NB;
}
// More taps: B bands of 2 outputs, h is the first one of the 4 whose weights lie together. With T2 the rows come in pairs,
// the first of each with T1 taps, the second with T2. P: negative values times slope
template <int B, int T> INL void mixTaps(const float *w, const float *x, float *a, float *b) {
  float p[T], q[T];
  ALL for (int t = 0; t < T; ++t) { p[t] = w[4 * t]; q[t] = w[4 * t + 1]; }
  ALL for (int i = 0; i < B + T - 1; ++i) {
    const float v = x[i];
    ALL for (int t = 0; t < T; ++t) if (i - t >= 0 && i - t < B) { a[i - t] = fma3(p[t], v, a[i - t]); b[i - t] = fma3(q[t], v, b[i - t]); }
  }
}
template <int B, int T1, int T2, bool P> INL void mixTile(const Mix &m, const float *w, const float *bias, const float *const *in, float *y0, float *y1, int f, const float *slope) {
  float a[B], b[B];
  { const float p = bias[0], q = bias[1]; ALL for (int i = 0; i < B; ++i) { a[i] = p; b[i] = q; } }
  for (int c = 0; c < m.C; ++c) {
    mixTaps<B, T1>(w, opaque(*in++ + f), a, b); w += 4 * T1;
    if (T2) { mixTaps<B, T2 ? T2 : 1>(w, opaque(*in++ + f), a, b); w += 4 * T2; }
  }
  const float sl = P ? *opaque(slope) : 0.0f;     // not before: there is no register left for it
  ALL for (int i = 0; i < B; ++i) y0[f + i] = P ? lean(a[i], sl) : a[i];
  ALL for (int i = 0; i < B; ++i) y1[f + i] = P ? lean(b[i], sl) : b[i];
}
template <int T1, int T2, bool P> static void __attribute__((noinline)) mix(const Mix &m, const float *const *in, float *const *out, int n, const float *slope = nullptr) {      // 33 or 65 bands
  for (int o = 0; o < m.R; o += 2) {
    const float *w = m.W + (o & ~3) * m.C * (T1 + T2) + (o & 2);
    int f = 0;
    for (; f + 11 <= n; f += 11) mixTile<11, T1, T2, P>(m, w, m.b + o, in, out[o], out[o + 1], f, slope);
    if (f < n) mixTile<10, T1, T2, P>(m, w, m.b + o, in, out[o], out[o + 1], f, slope);
  }
  e2Macs += (double)m.R * m.C * (T1 + T2) * n;
}
static void dense(const Mix &m, const float *x, float *y) {       // the same for one place; an even number of tiles
  const int size = 4 * m.C;
  for (int o = 0; o < m.R; o += 8) {
    const float *v = m.W + o * m.C, *w = v + size;
    float a0 = m.b[o], a1 = m.b[o + 1], a2 = m.b[o + 2], a3 = m.b[o + 3], a4 = m.b[o + 4], a5 = m.b[o + 5], a6 = m.b[o + 6], a7 = m.b[o + 7];
    for (int c = 0; c < m.C; ++c, v += 4, w += 4) {
      const float p = x[c];
      a0 = fma3(p, v[0], a0); a1 = fma3(p, v[1], a1); a2 = fma3(p, v[2], a2); a3 = fma3(p, v[3], a3);
      a4 = fma3(p, w[0], a4); a5 = fma3(p, w[1], a5); a6 = fma3(p, w[2], a6); a7 = fma3(p, w[3], a7);
    }
    y[o] = a0; y[o + 1] = a1; y[o + 2] = a2; y[o + 3] = a3; y[o + 4] = a4; y[o + 5] = a5; y[o + 6] = a6; y[o + 7] = a7;
  }
  e2Macs += (double)m.R * m.C;
}
// one channel: three frames (oldest first), three neighbouring bands of each
static void deep(const float *w, float b, const float *const *x, float *y, float slope) {
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7], w8 = w[8];
  for (int f = 0; f < NB; f += 11) {
    float s[11];
    ALL for (int i = 0; i < 11; ++i) s[i] = b;
    auto frame = [&](const float *v, float p, float q, float r) __attribute__((always_inline)) {
      v = opaque(v);
      ALL for (int i = 0; i < 13; ++i) {
        const float t = v[i];
        if (i < 11) s[i] = fma3(p, t, s[i]);
        if (i > 0 && i < 12) s[i - 1] = fma3(q, t, s[i - 1]);
        if (i > 1) s[i - 2] = fma3(r, t, s[i - 2]);
      }
    };
    frame(x[0] + f - 1, w0, w1, w2); frame(x[1] + f - 1, w3, w4, w5); frame(x[2] + f - 1, w6, w7, w8);
    ALL for (int i = 0; i < 11; ++i) y[f + i] = lean(s[i], slope);
  }
  e2Macs += 9 * NB;
}

// sound -> 3 x 129 bands
static void fSpectrum(Filter &F) {
  float *x = gScratch[0], *y = x + 1024;
  const int at = 256 * (F.frame - 1), all = F.all;
  for (int i = 0; i < 512; ++i) {
    const int p = at + i;
    x[2 * i] = p < 0 || p >= all ? 0.0f : (float)F.in[p & (KEPT - 1)] * F.win[i]; x[2 * i + 1] = 0;
  }
  cfft512<false, false>(x, y);
  memcpy(F.spec, y, sizeof F.spec);
  for (int k = 0; k < 257; ++k) { const float a = y[2 * k], b = y[2 * k + 1]; x[k] = fsq(fma3(a, a, fma3(b, b, 1e-12f))); }
  for (int c = 0; c < 3; ++c) {
    const float *s = c ? y + c - 1 : x; const int st = c ? 2 : 1;
    float *e = F.even[c] + Z, *o = F.odd[c] + Z;
    for (int i = 0; i < 64; i += 2, s += 2 * st) { e[i >> 1] = s[0]; o[i >> 1] = s[st]; }
    e[32] = s[0]; s += st;
    const int32_t *k = N.downK; const float *w = N.downW;
    for (int b = 0; b < 64; ++b, k += 2) {
      float v = 0; const float *q = s + st * k[0];
      for (int i = 0; i < k[1]; ++i, q += st) v = fma3(*q, w[i], v);
      w += k[1];
      if (b & 1) e[33 + (b >> 1)] = v; else o[32 + (b >> 1)] = v;
    }
  }
}
static void fFirst(Filter &F, int half) {         // 3 x 129 -> 16 x 65
  const float *in[6]; float *out[8];
  for (int c = 0; c < 3; ++c) { in[2 * c] = F.even[c] + Z - 1; in[2 * c + 1] = F.odd[c] + Z - 2; }
  Mix m = N.c0; m.W += half * 8 * 3 * 7; m.b += 8 * half; m.R = 8;
  for (int i = 0; i < 8; ++i) out[i] = F.e0[8 * half + i] + Z;
  mix<3, 4, false>(m, in, out, NA);
  for (int i = 0; i < 8; ++i) {
    const float *a = N.edge + 3 * (8 * half + i), *b = a + 48; float *y = out[i];
    for (int c = 0; c < 3; ++c) { y[0] = fma3(-a[c], F.even[c][Z], y[0]); y[64] = fma3(-b[c], F.even[c][Z + 64], y[64]); }
    for (int f = 0; f < NA; ++f) y[f] = lean(y[f], N.slope[0]);
  }
}
static void fSecond(Filter &F, int half) {        // 16 x 65 -> 16 x 33
  float *q = gScratch[0]; const float *in[16]; float *out[8];
  memset(q, 0, sizeof(float) * 16 * RB);
  for (int c = 0; c < 8; ++c, q += 2 * RB) {
    const float *s = F.e0[8 * half + c] + Z;
    for (int i = 0; i < 32; ++i) { q[Z + i] = s[2 * i]; q[RB + Z + i] = s[2 * i + 1]; }
    q[Z + 32] = s[64];
    in[2 * c] = q + Z - 1; in[2 * c + 1] = q + RB + Z - 1;
    out[c] = F.row[8 * half + c] = F.e1[8 * half + c] + Z;
  }
  mix<3, 2, true>(N.c1[half], in, out, NB, N.slope + 1);
}
static void add(float *const *x, const float *const *y, int from, int to, int n) {
  for (int c = from; c < to; ++c) { float *a = x[c]; const float *b = y[c]; for (int f = 0; f < n; ++f) a[f] += b[f]; }
}
// A unit works on the first 8 channels: three neighbouring bands mixed, then three frames of each, then back to 8, each of
// these louder or softer as their loudness over time suggests. Then the two halves are shuffled.
static void fUnitA(Filter &F, int k) {
  const float *in[8]; float *out[16];
  if (k > 2) add(F.row, F.keep[5 - k], 0, 16, NB);
  for (int c = 0; c < 8; ++c) in[c] = F.row[c] - 1;
  for (int c = 0; c < 16; ++c) out[c] = F.past[kFirst[k] + F.slot[k]][c] + Z;
  mix<3, 0, true>(N.b[k].p1, in, out, NB, N.slope + 2 + 2 * k);
}
static void fUnitB(Filter &F, int k) {
  const FilterModel::Unit &u = N.b[k];
  const int d = kApart[k], size = 2 * d + 1, now = F.slot[k];
  float *t = gScratch[0], *mid[16], *h[8];
  for (int c = 0; c < 16; ++c) {
    const float *x[3] = {F.past[kFirst[k] + (now + 1) % size][c] + Z, F.past[kFirst[k] + (now + 1 + d) % size][c] + Z, F.past[kFirst[k] + now][c] + Z};
    deep(u.dw + 9 * c, u.db[c], x, mid[c] = t + c * RB, N.slope[3 + 2 * k]);
  }
  F.slot[k] = (now + 1) % size;
  for (int c = 0; c < 8; ++c) h[c] = F.h[k][c] + Z;
  mix1(u.p2, mid, h);
  float x[24], g[32], a[16], b[16], *s = F.s[k];
  for (int c = 0; c < 8; ++c) {
    const float *v = h[c]; float s0 = v[32] * v[32], s1 = 0, s2 = 0, s3 = 0;
    for (int f = 0; f < 32; f += 4) { s0 = fma3(v[f], v[f], s0); s1 = fma3(v[f + 1], v[f + 1], s1); s2 = fma3(v[f + 2], v[f + 2], s2); s3 = fma3(v[f + 3], v[f + 3], s3); }
    x[c] = (s0 + s1 + s2 + s3) * (1.0f / NB);
  }
  memcpy(x + 8, s, sizeof(float) * 16);
  dense(u.zr, x, g); dense(u.nx, x, a); dense(u.nh, s, b);
  for (int i = 0; i < 32; i += 4) sigm4(g[i], g[i + 1], g[i + 2], g[i + 3]);
  for (int i = 0; i < 16; ++i) a[i] = fma3(g[16 + i], b[i], a[i]);
  for (int i = 0; i < 16; i += 4) tanh4(a[i], a[i + 1], a[i + 2], a[i + 3]);
  for (int i = 0; i < 16; ++i) s[i] = fma3(g[i], s[i] - a[i], a[i]);
  dense(u.fc, s, a); sigm4(a[0], a[1], a[2], a[3]); sigm4(a[4], a[5], a[6], a[7]);
  float *rest[8];
  for (int c = 0; c < 8; ++c) { const float q = a[c]; float *v = h[c]; for (int f = 0; f < NB; ++f) v[f] *= q; rest[c] = F.row[8 + c]; }
  for (int c = 0; c < 8; ++c) { F.row[2 * c] = h[c]; F.row[2 * c + 1] = rest[c]; }
  if (k < 3) memcpy(F.keep[k], F.row, sizeof F.row);
}
// Along the bands: half the channels (j / 2), upwards or downwards (j & 1), 4 values of memory
static void fBands(Filter &F, int k, int j) {
  const FilterModel::Pass &p = N.d[k];
  const float *in[8], *w = p.r[j]; float *g[12];
  for (int c = 0; c < 8; ++c) in[c] = F.row[8 * (j >> 1) + c];
  for (int c = 0; c < 12; ++c) g[c] = F.g[c] + Z;
  mix1(p.up[j], in, g);
  float h0 = 0, h1 = 0, h2 = 0, h3 = 0;
  float *o0 = F.o[4 * j] + Z, *o1 = F.o[4 * j + 1] + Z, *o2 = F.o[4 * j + 2] + Z, *o3 = F.o[4 * j + 3] + Z;
  for (int i = 0; i < NB; ++i) {
    const int f = j & 1 ? NB - 1 - i : i;
    auto tile = [&](const float *v, float &a, float &b, float &c, float &d) __attribute__((always_inline)) {
      a = fma3(v[0], h0, a); b = fma3(v[1], h0, b); c = fma3(v[2], h0, c); d = fma3(v[3], h0, d);
      a = fma3(v[4], h1, a); b = fma3(v[5], h1, b); c = fma3(v[6], h1, c); d = fma3(v[7], h1, d);
      a = fma3(v[8], h2, a); b = fma3(v[9], h2, b); c = fma3(v[10], h2, c); d = fma3(v[11], h2, d);
      a = fma3(v[12], h3, a); b = fma3(v[13], h3, b); c = fma3(v[14], h3, c); d = fma3(v[15], h3, d);
    };
    float z0 = g[0][f], z1 = g[1][f], z2 = g[2][f], z3 = g[3][f], r0 = g[4][f], r1 = g[5][f], r2 = g[6][f], r3 = g[7][f], n0 = w[48], n1 = w[49], n2 = w[50], n3 = w[51];
    tile(w, z0, z1, z2, z3); tile(w + 16, r0, r1, r2, r3); tile(w + 32, n0, n1, n2, n3);
    sigm4(r0, r1, r2, r3); sigm4(z0, z1, z2, z3);
    n0 = fma3(r0, n0, g[8][f]); n1 = fma3(r1, n1, g[9][f]); n2 = fma3(r2, n2, g[10][f]); n3 = fma3(r3, n3, g[11][f]);
    tanh4(n0, n1, n2, n3);
    h0 -= n0; h1 -= n1; h2 -= n2; h3 -= n3;
    h0 = fma3(z0, h0, n0); h1 = fma3(z1, h1, n1); h2 = fma3(z2, h2, n2); h3 = fma3(z3, h3, n3);
    o0[f] = h0; o1[f] = h1; o2[f] = h2; o3[f] = h3;
  }
  e2Macs += 48 * NB;
}
static void fNorm(Filter &F, int k, int j) {      // mixed, brought to the same loudness and added to the channels
  const FilterModel::Pass &p = N.d[k];
  const float *in[16]; float *t[16], *q = gScratch[0];
  for (int c = 0; c < 16; ++c) { in[c] = (j ? F.m[k][c] : F.o[c]) + Z; t[c] = q + c * RB; }
  mix1(p.fc[j], in, t);
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0, e0 = 0, e1 = 0, e2 = 0, e3 = 0;
  for (int c = 0; c < 16; ++c) {
    const float *v = t[c];
    for (int f = 0; f < 32; f += 4) {
      const float a = v[f], b = v[f + 1], g = v[f + 2], d = v[f + 3];
      s0 += a; s1 += b; s2 += g; s3 += d; e0 = fma3(a, a, e0); e1 = fma3(b, b, e1); e2 = fma3(g, g, e2); e3 = fma3(d, d, e3);
    }
    s0 += v[32]; e0 = fma3(v[32], v[32], e0);
  }
  const float mean = (s0 + s1 + s2 + s3) * (1.0f / (16 * NB)), r = 1.0f / fsq((e0 + e1 + e2 + e3) * (1.0f / (16 * NB)) - mean * mean + 1e-8f), off = -mean * r;
  const float *w = p.ln[j], *b = w + 16 * NB;
  for (int c = 0; c < 16; ++c, w += NB, b += NB) {
    const float *v = t[c], *x = F.row[c]; float *y = F.d[c] + Z;
    for (int f = 0; f < NB; ++f) y[f] = x[f] + fma3(fma3(v[f], r, off), w[f], b[f]);
    F.row[c] = y;
  }
}
static void fTime(Filter &F, int k, int j) {      // along the time: half the channels, 8 values of memory per band
  const FilterModel::Pass &p = N.d[k];
  const float *in[16]; float *g[16], *a[8], *q = gScratch[0];
  for (int c = 0; c < 8; ++c) { in[c] = F.row[8 * j + c]; in[8 + c] = F.m[k][8 * j + c] + Z; a[c] = F.g[16 + c] + Z; }
  for (int c = 0; c < 16; ++c) g[c] = F.g[c] + Z;
  mix1(p.zr[j], in, g); mix1(p.nx[j], in, a);
  float *b[8]; for (int c = 0; c < 8; ++c) b[c] = q + c * RB;
  mix1(p.nh[j], in + 8, b);
  for (int c = 0; c < 8; ++c) {
    float *h = F.m[k][8 * j + c] + Z; const float *z = g[c], *r = g[8 + c], *x = a[c], *y = b[c];
    for (int f = 0; f < NB; f += 4) {             // the last 3 of 36 lie behind the bands
      float n0 = r[f], n1 = r[f + 1], n2 = r[f + 2], n3 = r[f + 3], z0 = z[f], z1 = z[f + 1], z2 = z[f + 2], z3 = z[f + 3];
      sigm4(n0, n1, n2, n3); sigm4(z0, z1, z2, z3);
      n0 = fma3(n0, y[f], x[f]); n1 = fma3(n1, y[f + 1], x[f + 1]); n2 = fma3(n2, y[f + 2], x[f + 2]); n3 = fma3(n3, y[f + 3], x[f + 3]);
      tanh4(n0, n1, n2, n3);
      h[f] = fma3(z0, h[f] - n0, n0);
      if (f + 1 == NB) break;
      h[f + 1] = fma3(z1, h[f + 1] - n1, n1); h[f + 2] = fma3(z2, h[f + 2] - n2, n2); h[f + 3] = fma3(z3, h[f + 3] - n3, n3);
    }
  }
}
static void fWiden(Filter &F, int half) {         // 16 x 33 -> 16 x 65
  const float *in[8], *e1[16]; float *out[16], *q = gScratch[0];
  for (int c = 0; c < 16; ++c) { e1[c] = F.e1[c] + Z; out[c] = q + c * RB; }
  add(F.row, e1, 8 * half, 8 * half + 8, NB);
  for (int c = 0; c < 8; ++c) in[c] = F.row[8 * half + c] - 1;
  mix<3, 0, true>(N.c2[half], in, out, NB, N.slope + 14);
  for (int c = 0; c < 8; ++c) {
    const float *a = out[c], *b = out[8 + c], *e = F.e0[8 * half + c] + Z; float *y = F.u[8 * half + c] + Z;
    for (int i = 0; i < 32; ++i) { y[2 * i] = a[i] + e[2 * i]; y[2 * i + 1] = b[i] + e[2 * i + 1]; }
    y[64] = a[32] + e[64];
  }
}
static void fMask(Filter &F) {                    // 16 x 65 -> what each band is multiplied with: 2 x 129
  const float *in[16]; float *out[4];
  for (int c = 0; c < 16; ++c) in[c] = F.u[c] + Z - 1;
  for (int i = 0; i < 4; ++i) out[i] = F.m4[i];
  mix<3, 0, false>(N.c3, in, out, NA);
  for (int f = 0; f < NA; ++f) tanh4(out[0][f], out[1][f], out[2][f], out[3][f]);
}
static void fSound(Filter &F) {                   // -> 256 clean samples
  float *x = gScratch[0], *y = x + 1024;
  auto band = [&](int c, int b) __attribute__((always_inline)) { return F.m4[c + 2 * (b & 1)][b >> 1]; };
  const int32_t *k = N.upK; const float *w = N.upW;
  for (int q = 0; q <= 256; ++q) {
    float a, b;
    if (q < 65) { a = band(0, q); b = band(1, q); }
    else {
      a = b = 0;
      for (int i = 0; i < k[1]; ++i) { a = fma3(band(0, 65 + k[0] + i), w[i], a); b = fma3(band(1, 65 + k[0] + i), w[i], b); }
      w += k[1]; k += 2;
    }
    const float re = F.spec[2 * q], im = F.spec[2 * q + 1];
    const float u = fma3(re, a, -(im * b)), v = q & 255 ? fma3(im, a, re * b) : 0.0f;
    const int r = (512 - q) & 511;
    x[2 * q] = u; x[2 * q + 1] = v; x[2 * r] = u; x[2 * r + 1] = -v;
  }
  cfft512<true, false>(x, y);
  const int at = 256 * (F.frame - 1);
  if (at >= 0) {
    float *out = F.out + (at & (KEPT - 1)); const int16_t *in = F.in + (at & (KEPT - 1));
    for (int i = 0; i < 256; ++i) {
      const float v = fma3(y[2 * i], F.win[i] * 64.0f, F.carry[i]);                     // 32768 / 512: win has the scale of the samples in it
      out[i] = fma3(v < -1.0f ? -1.0f : v > 1.0f ? 1.0f : v, 0.8f, (float)in[i] * (0.2f / 32768));
    }
  }
  for (int i = 0; i < 256; ++i) F.carry[i] = y[2 * (256 + i)] * (F.win[256 + i] * 64.0f);
}

static Filter *gFilter;
static bool filterStep() {                        // the next frame; false: its samples are not there yet, or its sound has no room
  Filter &F = *gFilter;
  const int at = 256 * (F.frame - 1);
  if (at >= F.all || (F.got < F.all && F.got < at + 512) || at + 256 - F.used > KEPT) return false;
  const int64_t t0 = e2Micros();
  fSpectrum(F);
  fFirst(F, 0); fFirst(F, 1);
  fSecond(F, 0); fSecond(F, 1);
  for (int k = 0; k < 3; ++k) { fUnitA(F, k); fUnitB(F, k); }
  for (int k = 0; k < 2; ++k) {
    for (int q = 0; q < 4; ++q) fBands(F, k, q);
    fNorm(F, k, 0); fTime(F, k, 0); fTime(F, k, 1); fNorm(F, k, 1);
  }
  for (int k = 3; k < 6; ++k) { fUnitA(F, k); fUnitB(F, k); }
  fWiden(F, 0); fWiden(F, 1);
  fMask(F); fSound(F);
  F.done = 256 * F.frame; ++F.frame;
  e2FilterUs += e2Micros() - t0;
  return true;
}
static void filterStop() { gFilter = nullptr; }   // before its memory goes
static void filterStart(Filter *f, int16_t *in, float *out) {             // all zeros but for:
  Filter &F = *f;
  F.in = in; F.out = out; F.all = 1 << 30;
  for (int i = 0; i < 512; ++i) F.win[i] = (float)(sin(M_PI * i / 512) / 32768);
  e2FilterUs = 0;
  gFilter = f;
}
static int filterPut(const int16_t *x, int n) {   // -> how many of them there was room for
  Filter &F = *gFilter;
  n = imin(n, KEPT - (F.got - F.done));
  for (int i = 0; i < n;) {
    const int at = (F.got + i) & (KEPT - 1), k = imin(n - i, KEPT - at);
    memcpy(F.in + at, x + i, sizeof(int16_t) * (size_t)k); i += k;
  }
  F.got += n;
  return n;
}
static int filterHave(const float *&x) {          // clean samples in one stretch
  Filter &F = *gFilter;
  const int at = F.used & (KEPT - 1);
  x = F.out + at;
  return imin(imin(F.done, F.all) - F.used, KEPT - at);
}
static void filterTaken(int n) { gFilter->used += n; }
