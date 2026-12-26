// Ember voice codec. Copyright (c) 2026 LowMesh LLC.
// SPDX-License-Identifier: CC-BY-NC-4.0
// Ember (see e2_engine.h): the receiver; the sender is in e2_sender.inl.
//
// Time runs in three steps: packets (25/s), slow frames (125/s, 5 per packet), fast frames (250/s, 10 per packet).
// Float tensors are [channel][time]; the kernels work on tiles [row][16 time steps] of int8.
//
// Block (the one building block of reader and finisher): every channel looks at 5 or 7 neighbours in time (float),
// all channels of a time step are brought to mean 0 and power 1 and to 8 bits ("prepare"), then two matrix
// products with a GELU table between them, and the result is added to the block's input.
//
// Layers need some future. Each one therefore runs a few frames behind the one before it and keeps the last
// frames of its input ("hist"); where a layer would look before the start or behind the end of the message it
// sees zeros, as in training. So the result does not depend on how the message is cut into pieces.
#include "e2_engine.h"

#include <initializer_list>
#include <type_traits>
#include <math.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "Ember needs a processor that stores the low byte first (little-endian)"
#endif
// The two kernels all matrix products go through. A port may put its own vector code here, as long as it gives
// exactly the numbers of the plain C ones.
#define E2_BCAST e2_c_bcast
#define E2_DOTQ e2_c_dotq

const char *const e2CatName[E2_CATS] = {"unpack", "prepare", "first product", "second product", "other products", "first voice", "spectra", "other"};
int64_t e2Us[E2_CATS];
double e2Macs;
void (*e2Tap)(const char *what, int t, const float *v, int n);

enum { PK = 16, S1 = 80, S0 = 160 };          // packets, slow and fast frames per piece
enum { BINS = 257, NFFT = 512 };
static const float kPi = 3.14159265358979f;

#define INL static inline __attribute__((always_inline))
INL int r16(int n) { return (n + 15) & ~15; }
INL int imin(int a, int b) { return a < b ? a : b; }
INL int imax(int a, int b) { return a > b ? a : b; }

// ---------------------------------------------------------------- floats, the same on every machine
// (compile with -ffp-contract=off; what may be fused is written as fma)
#if defined(__FLT_EVAL_METHOD__) && (__FLT_EVAL_METHOD__ == 1 || __FLT_EVAL_METHOD__ == 2)
#error "Ember needs float arithmetic without extra precision (on 32-bit x86: -msse2 -mfpmath=sse)"
#endif
// a * b + c, rounded once. Where the processor has no instruction for it, the C library is not asked: not every one
// rounds it right. a * b is exact in a double; the sum is rounded "to odd" (the neighbour with a 1 as its last bit,
// if it is not exact), and then rounding to a float gives what rounding the exact value would have given.
INL float fmaSoft(float a, float b, float c) {
  const double p = (double)a * (double)b, z = (double)c;
  double s = p + z;
  const double t = s - p, e = (p - (s - t)) + (z - t);          // what the sum lost
  if (e != 0 && s - s == 0) {                     // not exact, and a number
    uint64_t u; memcpy(&u, &s, sizeof u);
    if (!(u & 1)) { u += (e > 0) == (s > 0) ? 1 : (uint64_t)-1; memcpy(&s, &u, sizeof u); }
  }
  return (float)s;
}
#if !defined(__x86_64__) && !defined(__i386__)                // ARM, RISC-V and others: round to nearest even is the mode they start in
INL int rne(float x) { return (int)__builtin_lrintf(x); }
#if defined(__FP_FAST_FMAF) || defined(__aarch64__) || defined(__ARM_FEATURE_FMA) || (defined(__riscv_flen) && __riscv_flen >= 32)
INL float fma3(float a, float b, float c) { return __builtin_fmaf(a, b, c); }          // one instruction
#else
INL float fma3(float a, float b, float c) { return fmaSoft(a, b, c); }
#endif
INL float fsq(float x) { return __builtin_sqrtf(x); }
INL float flim(float x) { return x < -127.0f ? -127.0f : x > 127.0f ? 127.0f : x; }
#else
INL int rne(float x) { return _mm_cvtss_si32(_mm_set_ss(x)); }
#ifdef __FMA__
INL float fma3(float a, float b, float c) { return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c))); }
#else                                             // an x86 without that instruction (older ones, emulators): slower, same result
INL float fma3(float a, float b, float c) { return fmaSoft(a, b, c); }
#endif
INL float fsq(float x) { return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x))); }
INL float flim(float x) { return x < -127.0f ? -127.0f : x > 127.0f ? 127.0f : x; }
#endif
INL int8_t q8(float x) { return (int8_t)rne(flim(x)); }

INL float fexp(float x) {
  const float t = x * 1.44269504088896f;
  int i = rne(t);
  i = i > 126 ? 126 : i < -126 ? -126 : i;
  const float f = t - (float)i;
  float p = fma3(1.54035304e-4f, f, 1.33335581e-3f);
  p = fma3(p, f, 9.61812911e-3f); p = fma3(p, f, 5.55041087e-2f); p = fma3(p, f, 2.40226507e-1f);
  p = fma3(p, f, 6.93147181e-1f); p = fma3(p, f, 1.0f);
  union { float f; int32_t i; } u; u.f = p; u.i += i << 23;
  return u.f;
}
// natural logarithm and log2, x > 0
INL float flog2(float x) {
  union { float f; int32_t i; } u; u.f = x;
  const int e = ((u.i - 0x3f3504f3) >> 23);       // mantissa from .707 to 1.414
  u.i -= e << 23;
  const float m = u.f - 1.0f, s = m / (u.f + 1.0f), z = s * s;        // 2 atanh(s) / ln 2
  const float p = fma3(fma3(fma3(0.43429448f, z, 0.57707802f), z, 0.96179669f), z, 2.88539f);
  return fma3(p, s, (float)e);
}
INL float fdb(float x) { return flog2(x) * 3.01029995663981f; }                           // 10 log10(x)
INL float sigm(float x) { return 1.0f / (1.0f + fexp(-x)); }
INL float ftanh(float x) { const float e = fexp(2.0f * (x > 20.0f ? 20.0f : x < -20.0f ? -20.0f : x)); return (e - 1.0f) / (e + 1.0f); }
// sine and cosine of an angle in turns
INL void sct(float t, float &s, float &c) {
  const float a = t * 4.0f;
  const int q = rne(a);
  const float x = (a - (float)q) * 1.57079632679490f, z = x * x;
  const float sn = fma3(fma3(fma3(-1.95152959e-4f, z, 8.33216087e-3f), z, -1.66666546e-1f) * z, x, x);
  const float cn = fma3(fma3(fma3(fma3(2.44331571e-5f, z, -1.38873163e-3f), z, 4.16666457e-2f), z, -0.5f), z, 1.0f);
  const float a0 = (q & 1) ? cn : sn, b0 = (q & 1) ? sn : cn;
  s = (q & 2) ? -a0 : a0;
  c = ((q + 1) & 2) ? -b0 : b0;
}
INL void sc(float x, float &s, float &c) { sct(x * 0.159154943091895f, s, c); }
INL float sinU(uint32_t p) { float s, c; sct((float)(int32_t)p * 2.3283064365387e-10f, s, c); return s; }   // p: 2^32 per turn
INL float cosU(uint32_t p) { float s, c; sct((float)(int32_t)p * 2.3283064365387e-10f, s, c); return c; }

// ---------------------------------------------------------------- plain C kernels
static void e2_c_bcast(const int8_t *w, const int8_t *x, uint32_t n16, int32_t *out) {
  int32_t a[16] = {0};
  for (uint32_t i = 0; i < n16 * 16; ++i)
    for (int l = 0; l < 16; ++l) a[l] += (int32_t)w[i] * x[(size_t)i * 16 + l];
  memcpy(out, a, sizeof a);
}
static void e2_c_dotq(const int8_t *w, const int8_t *x, uint32_t n16, uint32_t nt, int8_t *out, int32_t shift, int32_t bias, uint32_t step) {
  for (uint32_t k = 0; k < nt; ++k, x += (size_t)n16 * 256, out += step) {
    int32_t a[16];
    e2_c_bcast(w, x, n16, a);
    for (int l = 0; l < 16; ++l) {
      const int v = (a[l] + bias) >> shift;
      out[l] = (int8_t)(v > 127 ? 127 : v < -128 ? -128 : v);
    }
  }
}

// ---------------------------------------------------------------- model
struct In8 { int C = 0; const float *k = nullptr, *o = nullptr; };                                // int8 = x * k + o
struct Prod { int R = 0, Cp = 0; const int8_t *W = nullptr; const float *r = nullptr, *b = nullptr; };   // y = (W z) * r + b
struct Blk {
  int C = 0, H = 0, K = 0;
  const float *dw = nullptr, *db = nullptr;
  In8 in;
  const int8_t *A = nullptr, *sh = nullptr, *ti = nullptr;
  const int32_t *B = nullptr;
  Prod Q;
};
struct Model {
  int words = 0, nenv = 0, nvoi = 0, calm = 0, crisp = 0;
  const int8_t *gelu = nullptr;
  const float *cb = nullptr, *vw = nullptr, *voiceW = nullptr, *voiceB = nullptr, *bend = nullptr, *drop = nullptr;
  const int32_t *envK = nullptr, *voiK = nullptr;
  const float *envW = nullptr, *voiW = nullptr;
  float line0 = 0, line1 = 0, level = 0;
  In8 preI, upI, pitchI, up2I, cI, inpI, outI;
  Prod pre, up[5], pitch, up2[2], env, voi, inp, guide, out, phase;
  In8 phaseI;
  Blk b2[4], b1[5], b0, fin[6];
  Blk readEnd, finEnd;                            // only the norm: K = 0
  bool known = false, ok = false;                 // what both directions need is there; the receiver is
};
static Model M;

// The file: Head, its parts, the list of all arrays, zeros up to a multiple of 512; then the parts, each from a multiple of
// 512 on and with a sum over its 32-bit words. Places are counted from the start of the file.
struct Head { char magic[4]; uint32_t arrays, parts, bytes, a, b, stamp, none; };       // bytes: with both lists; a, b: sum over them
struct Part { char name[12]; uint32_t what, at, bytes, a, b; };                         // what: E2_SEND, E2_RECEIVE or both need it
struct Entry { char name[24]; uint32_t type, n, at; };
enum { MAXPARTS = 8, SECTOR = 512 };
struct File {
  const Head *head = nullptr; const Part *part = nullptr; const Entry *dir = nullptr;
  const uint8_t *base[MAXPARTS] = {};                // where each part is in memory, nullptr: it is not
  int next = 0;                                   // arrays are asked for nearly in their order
  bool bad = false;
  const Entry *find(const char *name) {
    for (int k = 0, count = (int)head->arrays; k < count; ++k) {
      const Entry *e = dir + (next + k) % count;
      if (!strncmp(e->name, name, sizeof e->name)) { next = (int)(e - dir) + 1; return e; }
    }
    return nullptr;
  }
  const uint8_t *place(const Entry &e) const {
    const uint32_t bytes = e.n * (e.type == 1 ? 1 : 4);
    for (uint32_t p = 0; p < head->parts; ++p)
      if (base[p] && e.at >= part[p].at && bytes <= part[p].bytes && e.at - part[p].at <= part[p].bytes - bytes) return base[p] + (e.at - part[p].at);
    return nullptr;
  }
  bool has(const char *name) { const Entry *e = find(name); return e && place(*e); }
  const void *get(const char *name, int type, int &n) {
    const Entry *e = find(name);
    const uint8_t *p = e && (int)e->type == type && !(e->at & 15) ? place(*e) : nullptr;
    if (p) { n = (int)e->n; return p; }
    if (!bad) e2Log("! model file: no array '%s'\n", name);
    bad = true; n = 0;
    return nullptr;
  }
  const float *f(const char *name, int want = 0) { int n; const float *p = (const float *)get(name, 0, n); size(name, n, want); return p; }
  const int8_t *b(const char *name, int &n) { return (const int8_t *)get(name, 1, n); }
  const int32_t *i(const char *name, int want = 0) { int n; const int32_t *p = (const int32_t *)get(name, 2, n); size(name, n, want); return p; }
  void size(const char *name, int n, int want) {
    if (!bad && want && n != want) { e2Log("! model file: '%s' has %d values, not %d\n", name, n, want); bad = true; }
  }
};
static const char *cat(char *buf, const char *a, const char *b) { strcpy(buf, a); strcat(buf, b); return buf; }
static void rdIn(File &f, const char *n, In8 &q, int C) {
  char s[40]; q.C = C;
  q.k = f.f(cat(s, n, ".in.k"), C); q.o = f.f(cat(s, n, ".in.o"), C);
}
static void rdProd(File &f, const char *n, Prod &p, int R, int C) {
  char s[40]; int k;
  p.R = R; p.Cp = r16(C);
  p.W = f.b(cat(s, n, ".W"), k); f.size(s, k, R * p.Cp);
  p.r = f.f(cat(s, n, ".r"), R); p.b = f.f(cat(s, n, ".b"), R);
}
static void rdBlk(File &f, const char *n, Blk &b) {
  char s[40]; int k;
  const int32_t *z = f.i(cat(s, n, ".size"), 3);
  if (f.bad) return;
  b.C = z[0]; b.H = z[1]; b.K = z[2];
  if ((b.K != 5 && b.K != 7) || (b.C & 15) || (b.H & 15)) { e2Log("! model file: block '%s' has a shape the engine does not know\n", n); f.bad = true; return; }
  b.dw = f.f(cat(s, n, ".dw"), b.C * b.K); b.db = f.f(cat(s, n, ".db"), b.C);
  rdIn(f, n, b.in, b.C);
  b.A = f.b(cat(s, n, ".A"), k); f.size(s, k, b.H * b.C);
  b.B = f.i(cat(s, n, ".B"), b.H);
  b.sh = f.b(cat(s, n, ".sh"), k); f.size(s, k, b.H);
  b.ti = f.b(cat(s, n, ".ti"), k); f.size(s, k, b.H);
  rdProd(f, cat(s, n, ".Q"), b.Q, b.C, b.H);
}

static int8_t *gArena;
static size_t gArenaBytes, gArenaAll;             // without and with the two scratch areas at its end
enum { SCRATCH = 2 * 1024 + 4 * 260 };            // floats for the FFT parts, twice, at the end of the arena
static float *gScratch[2];

// spectrum and voice share are straight lines between their points: for each stretch its first bin, how many bins,
// where the first one lies between points k and k + 1 and how far apart the bins are
struct Segs { int n = 0; struct Seg { int k, b, c; float g0, dg; } s[64]; };
static Segs gEnv, gVoi;
static void segments(Segs &q, const int32_t *k, const float *w) {
  q.n = 0;
  for (int b = 0; b < BINS && q.n < 64;) {
    int c = 1;
    while (b + c < BINS && k[b + c] == k[b]) ++c;
    Segs::Seg &g = q.s[q.n++];
    g.k = k[b]; g.b = b; g.c = c; g.g0 = w[2 * b + 1];
    g.dg = c > 1 ? (w[2 * (b + c - 1) + 1] - g.g0) / (float)(c - 1) : 0.0f;
    b += c;
  }
}

// ---------------------------------------------------------------- spectra
static float gTw[2 * NFFT];                       // cos, sin of 2 pi k / 512
static float gHann256[256], gHann128[256], gHann512[512], gCalm[256];
static int gAhead, gPast;

// Complex, 512 points, radix 8 without bit reversal: the values travel through memory three times. Two real signals
// share one transform.
// FEW: the second half of the input is zero and not read. TW: the outputs are turned by the angle ps (of 512 per turn).
template <bool INV, bool FEW, bool TW> INL void fly8(const float *a, float *o, int st, int ps) {
  float t0r = a[0], t0i = a[1], t1r = a[128], t1i = a[129], t2r = a[256], t2i = a[257], t3r = a[384], t3i = a[385];
  float t4r = t0r, t4i = t0i, t5r = t1r, t5i = t1i, t6r = t2r, t6i = t2i, t7r = t3r, t7i = t3i;
  if (!FEW) {
    const float b0r = a[512], b0i = a[513], b1r = a[640], b1i = a[641], b2r = a[768], b2i = a[769], b3r = a[896], b3i = a[897];
    t4r = t0r - b0r; t4i = t0i - b0i; t0r += b0r; t0i += b0i;
    t5r = t1r - b1r; t5i = t1i - b1i; t1r += b1r; t1i += b1i;
    t6r = t2r - b2r; t6i = t2i - b2i; t2r += b2r; t2i += b2i;
    t7r = t3r - b3r; t7i = t3i - b3i; t3r += b3r; t3i += b3i;
  }
  const float u0r = t0r + t2r, u0i = t0i + t2i, u2r = t0r - t2r, u2i = t0i - t2i;
  const float u1r = t1r + t3r, u1i = t1i + t3i, u3r = t1r - t3r, u3i = t1i - t3i;
  const float f0r = u0r + u1r, f0i = u0i + u1i, f4r = u0r - u1r, f4i = u0i - u1i;
  const float f2r = u2r + u3i, f2i = u2i - u3r, f6r = u2r - u3i, f6i = u2i + u3r;
  const float h = 0.707106781186548f;
  const float v1r = (t5r + t5i) * h, v1i = (t5i - t5r) * h, v3r = (t7i - t7r) * h, v3i = (t7r + t7i) * h;      // v3i: minus
  const float c0r = t4r + t6i, c0i = t4i - t6r, c2r = t4r - t6i, c2i = t4i + t6r;
  const float c1r = v1r + v3r, c1i = v1i - v3i, er = v1r - v3r, ei = v1i + v3i;
  const float f1r = c0r + c1r, f1i = c0i + c1i, f5r = c0r - c1r, f5i = c0i - c1i;
  const float f3r = c2r + ei, f3i = c2i - er, f7r = c2r - ei, f7i = c2i + er;
  o[0] = f0r; o[1] = f0i;
  // backwards is the same with the outputs in the other order
  auto put = [&](int k, float r, float i) __attribute__((always_inline)) {
    float *p = o + k * st;
    if (!TW) { p[0] = r; p[1] = i; return; }
    const float *t = gTw + 2 * k * ps;
    const float c = t[0], s = t[1];
    if (INV) { p[0] = fma3(r, c, -(i * s)); p[1] = fma3(i, c, r * s); }
    else { p[0] = fma3(r, c, i * s); p[1] = fma3(i, c, -(r * s)); }
  };
  put(INV ? 7 : 1, f1r, f1i); put(INV ? 6 : 2, f2r, f2i); put(INV ? 5 : 3, f3r, f3i); put(4, f4r, f4i);
  put(INV ? 3 : 5, f5r, f5i); put(INV ? 2 : 6, f6r, f6i); put(INV ? 1 : 7, f7r, f7i);
}
template <bool INV, bool FEW> static void __attribute__((noinline)) cfft512(float *x, float *y) {         // x -> y, x is overwritten
  fly8<INV, FEW, false>(x, y, 2, 0);
  for (int p = 1; p < 64; ++p) fly8<INV, FEW, true>(x + 2 * p, y + 16 * p, 2, p);
  for (int q = 0; q < 8; ++q) fly8<INV, false, false>(y + 2 * q, x + 2 * q, 16, 0);
  for (int p = 1; p < 8; ++p)
    for (int q = 0; q < 8; ++q) fly8<INV, false, true>(y + 16 * p + 2 * q, x + 128 * p + 2 * q, 16, 8 * p);
  for (int q = 0; q < 64; ++q) fly8<INV, false, false>(x + 2 * q, y + 2 * q, 128, 0);
}
// scale * e^(+-spectrum) for every bin; e^ of a straight line is a row in which each value is the last one times the same
INL void ampl(const float *e, float sign, float scale, float *a) {
  for (int i = 0; i < gEnv.n; ++i) {
    const Segs::Seg &g = gEnv.s[i];
    const float e0 = e[g.k], d = e[g.k + 1] - e0;
    float v = scale * fexp(sign * fma3(g.g0, d, e0));
    float *p = a + g.b;
    p[0] = v;
    if (g.c > 1) {
      const float r = fexp(sign * g.dg * d);
      for (int j = 1; j < g.c; ++j) { v *= r; p[j] = v; }
    }
  }
}

void e2Init(int8_t *arena, size_t bytes) {
  gArena = arena; gArenaAll = bytes & ~(size_t)63; gArenaBytes = gArenaAll - 2 * sizeof(float) * SCRATCH;
  gScratch[0] = (float *)(arena + gArenaAll) - SCRATCH; gScratch[1] = gScratch[0] - SCRATCH;
  for (int k = 0; k < NFFT; ++k) { gTw[2 * k] = (float)cos(2 * M_PI * k / NFFT); gTw[2 * k + 1] = (float)sin(2 * M_PI * k / NFFT); }
  for (int k = 0; k < 256; ++k) gHann256[k] = (float)(0.5 - 0.5 * cos(2 * M_PI * k / 256));
  for (int k = 0; k < 256; ++k) gHann128[k] = k < 64 || k >= 192 ? 0.0f : (float)(1 - cos(2 * M_PI * (k - 64) / 128));
  for (int k = 0; k < 512; ++k) gHann512[k] = (float)(0.5 - 0.5 * cos(2 * M_PI * k / 512));
}

static void loadOdds(File f);
static void dropOdds();
static void dropColour();
static void loadColour(File &f);
static void loadFilter(File f);
static void dropFilter();
static void loadSender(File f);
static void dropSender();
void e2Unload() { e2End(); e2SendDrop(); dropSender(); dropFilter(); dropColour(); dropOdds(); M = Model(); }
int e2PacketBytes() { return M.known ? 1 + M.words : 0; }
bool e2CanReceive() { return M.ok; }

static void loadReceiver(File f) {
  if (!f.has("b0.size")) return;
  Model m = M;
  const int32_t *z = f.i("sizes", 7);
  if (f.bad) return;
  m.nenv = z[1]; m.nvoi = z[2]; m.calm = z[3]; m.crisp = z[4];
  for (int i = 0; i < 4; ++i) { char s[8] = "b2.0"; s[3] = (char)('0' + i); rdBlk(f, s, m.b2[i]); }
  for (int i = 0; i < 5; ++i) { char s[8] = "b1.0"; s[3] = (char)('0' + i); rdBlk(f, s, m.b1[i]); }
  rdBlk(f, "b0", m.b0);
  for (int i = 0; i < 6; ++i) { char s[8] = "fin.0"; s[4] = (char)('0' + i); rdBlk(f, s, m.fin[i]); }
  if (f.bad) return;
  const int C2 = m.b2[0].C, C1 = m.b1[0].C, C0 = m.b0.C, CF = m.fin[0].C;
  rdIn(f, "pre", m.preI, 8 * m.words); rdProd(f, "pre.0", m.pre, C2, 8 * m.words * 5);
  rdIn(f, "up", m.upI, C2);
  for (int i = 0; i < 5; ++i) { char s[8] = "up.0"; s[3] = (char)('0' + i); rdProd(f, s, m.up[i], C1, C2 * 3); }
  rdIn(f, "pitch", m.pitchI, 9); rdProd(f, "pitch.0", m.pitch, C1, 45);
  rdIn(f, "up2", m.up2I, C1); rdProd(f, "up2.0", m.up2[0], C0, 2 * C1); rdProd(f, "up2.1", m.up2[1], C0, 2 * C1);
  rdIn(f, "env", m.cI, C0); rdProd(f, "env.0", m.env, m.nenv, C0); rdProd(f, "voi.0", m.voi, m.nvoi, C0);
  rdIn(f, "inp", m.inpI, 4 * BINS); rdProd(f, "inp.0", m.inp, CF, 4 * BINS); rdProd(f, "guide.0", m.guide, CF, 2 * C0);
  rdIn(f, "out", m.outI, CF); rdProd(f, "out.0", m.out, 5 * BINS, CF);
  rdIn(f, "phase", m.phaseI, m.nenv); rdProd(f, "phase.0", m.phase, BINS, m.nenv);
  m.vw = f.f("vw", C2 + 1); m.voiceW = f.f("voice.w", C2 * C2); m.voiceB = f.f("voice.b", C2);
  m.bend = f.f("bend", C1 + 1); m.drop = f.f("drop", 2 * (C1 + 1));
  m.envK = f.i("envmap.k", BINS); m.envW = f.f("envmap.w", 2 * BINS);
  m.voiK = f.i("voimap.k", BINS); m.voiW = f.f("voimap.w", 2 * BINS);
  const float *l = f.f("pitch.line", 2), *lv = f.f("level", 1);
  if (f.bad) return;
  if (m.calm < 3 || m.calm > 255 || !m.crisp || m.nenv > 64 || m.nvoi > 32) { e2Log("! model file: settings the engine does not know\n"); return; }
  m.line0 = l[0]; m.line1 = l[1]; m.level = lv[0];
  m.readEnd.C = C0; m.readEnd.in = m.cI; m.finEnd.C = CF; m.finEnd.in = m.outI;
  segments(gEnv, m.envK, m.envW); segments(gVoi, m.voiK, m.voiW);
  gAhead = imin(m.calm / 2, 20); gPast = m.calm - 1 - gAhead;
  double sum = 0;
  for (int pass = 0; pass < 2; ++pass)
    for (int i = 0; i < m.calm; ++i) {
      const double k = i <= gPast ? (i + 1.0) / (gPast + 1) : (double)(m.calm - i) / (gAhead + 1), v = 0.5 - 0.5 * cos(M_PI * k);
      if (pass) gCalm[i] = (float)(v / sum); else sum += v;
    }
  m.ok = true;
  M = m;
}
static bool use(File f, int what) {               // everything wanted is in memory; 0: all that is in there
  const bool any = !what;
  if (any) what = E2_BOTH;
  const int32_t *z = f.i("sizes", 7);
  if (f.bad) return false;
  int n;
  M.words = z[0];
  if (M.words < 1 || M.words > 16) { e2Log("! model file: %d words in a packet\n", M.words); return false; }
  M.gelu = f.b("gelu", n); M.cb = f.f("words", M.words * 256 * 8);
  M.known = !f.bad;
  if (M.known) loadOdds(f);
  if (M.known && e2CanPack()) loadColour(f);
  if (M.known && what & E2_RECEIVE) loadReceiver(f);
  if (M.known && what & E2_SEND) { loadFilter(f); loadSender(f); }
  const bool r = e2CanReceive(), w = e2CanSend();
  if (!M.known || (any ? !r && !w : (what & E2_RECEIVE && !r) || (what & E2_SEND && !w))) { e2Log("! the model file does not have all that is wanted\n"); e2Unload(); return false; }
  return true;
}

// sum over 32-bit words
struct Sum { uint32_t a = 1, b = 0; };
static void sumUp(Sum &s, const uint32_t *from, size_t words) {
  uint32_t a = s.a, b = s.b;
  for (size_t i = 0; i < words; ++i) { a += from[i]; b += a; }
  s.a = a; s.b = b;
}
static bool headFits(const Head &h) {             // plausible, before the rest of it is read
  return !memcmp(h.magic, "E2M2", 4) && h.parts && h.parts <= MAXPARTS && h.arrays && !(h.bytes & (SECTOR - 1)) &&
         sizeof(Head) + sizeof(Part) * h.parts + sizeof(Entry) * (uint64_t)h.arrays <= h.bytes;
}
static bool listIn(const uint8_t *d, File &f) {   // d: all `bytes` of the head
  f.head = (const Head *)d; f.part = (const Part *)(d + sizeof(Head)); f.dir = (const Entry *)(f.part + f.head->parts);
  Sum s; sumUp(s, (const uint32_t *)(d + sizeof(Head)), (f.head->bytes - sizeof(Head)) / 4);
  return s.a == f.head->a && s.b == f.head->b;
}
bool e2LoadAt(const uint8_t *file, size_t bytes, int what) {
  e2Unload();
  File f;
  if (bytes < SECTOR || (uintptr_t)file & 15 || !headFits(*(const Head *)file) || ((const Head *)file)->bytes > bytes || !listIn(file, f)) { e2Log("! not an E2M2 model file at a multiple of 16\n"); return false; }
  for (uint32_t p = 0; p < f.head->parts; ++p) {
    if ((size_t)f.part[p].at + f.part[p].bytes > bytes) { e2Log("! model file cut short\n"); return false; }
    f.base[p] = file + f.part[p].at;
    if (what && !(f.part[p].what & (uint32_t)what)) continue;
    Sum s; sumUp(s, (const uint32_t *)f.base[p], f.part[p].bytes / 4);
    if (s.a != f.part[p].a || s.b != f.part[p].b) { e2Log("! model file: part '%s' is damaged\n", f.part[p].name); return false; }
  }
  return use(f, what);
}

// ---------------------------------------------------------------- timing; work in two halves
struct Timer {
  int c; int64_t t0;
  explicit Timer(int k) : c(k), t0(e2Micros()) {}
  ~Timer() { e2Us[c] += e2Micros() - t0; }
};
// Some work is written for two halves of its rows, each half with scratch memory of its own: fn(arg, 0, at), fn(arg, at, n)
typedef void (*E2Job)(void *arg, int a, int b);
static void split2(E2Job fn, void *arg, int at, int n) {
  fn(arg, 0, at); fn(arg, at, n);
}

// ---------------------------------------------------------------- products
// emit(row, tile, sums): for every output row and tile
template <class F> INL void product(const Prod &p, const int8_t *z, int nt, F emit) {
  int32_t acc[16] __attribute__((aligned(16)));
  for (int o = 0; o < p.R; ++o)
    for (int k = 0; k < nt; ++k) {
      E2_BCAST(p.W + (size_t)o * p.Cp, z + (size_t)k * p.Cp * 16, (uint32_t)p.Cp >> 4, acc);
      emit(o, k, acc);
    }
  e2Macs += (double)p.R * p.Cp * 16 * nt;
}
// Tile of 16 time steps: rows (channel, tap), z[c][t + tap * 1]; one row of the source per channel, stride zs.
static void gather(int8_t *tile, const int8_t *z, int zs, int C, int taps, int hop, int Cp) {
  int8_t *d = tile;
  for (int c = 0; c < C; ++c)
    for (int j = 0; j < taps; ++j, d += 16) {
      const int8_t *s = z + (size_t)c * zs + j;
      if (hop == 1) memcpy(d, s, 16);
      else for (int l = 0; l < 16; ++l) d[l] = s[l * hop];
    }
  if (C * taps < Cp) memset(d, 0, (size_t)(Cp - C * taps) * 16);
}

// ---------------------------------------------------------------- block
// "prepare": 16 time steps at a time, in two halves of the channels: first the convolutions and sums of both, then
// each half is brought to 8 bits with the sums of both.
struct Pre {
  const Blk *b; const float *in; int is, t0, nt; int8_t *z; float *tmp;
  float sum[10][2][32];
};
INL void dw7(const float *w, float b, const float *x, float *y) {
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5], w6 = w[6];
  float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3], x4 = x[4], x5 = x[5];
  for (int l = 0; l < 16; l += 4) {
    const float x6 = x[l + 6], x7 = x[l + 7], x8 = x[l + 8], x9 = x[l + 9];
    float a0 = fma3(x0, w0, b), a1 = fma3(x1, w0, b), a2 = fma3(x2, w0, b), a3 = fma3(x3, w0, b);
    a0 = fma3(x1, w1, a0); a1 = fma3(x2, w1, a1); a2 = fma3(x3, w1, a2); a3 = fma3(x4, w1, a3);
    a0 = fma3(x2, w2, a0); a1 = fma3(x3, w2, a1); a2 = fma3(x4, w2, a2); a3 = fma3(x5, w2, a3);
    a0 = fma3(x3, w3, a0); a1 = fma3(x4, w3, a1); a2 = fma3(x5, w3, a2); a3 = fma3(x6, w3, a3);
    a0 = fma3(x4, w4, a0); a1 = fma3(x5, w4, a1); a2 = fma3(x6, w4, a2); a3 = fma3(x7, w4, a3);
    a0 = fma3(x5, w5, a0); a1 = fma3(x6, w5, a1); a2 = fma3(x7, w5, a2); a3 = fma3(x8, w5, a3);
    a0 = fma3(x6, w6, a0); a1 = fma3(x7, w6, a1); a2 = fma3(x8, w6, a2); a3 = fma3(x9, w6, a3);
    y[l] = a0; y[l + 1] = a1; y[l + 2] = a2; y[l + 3] = a3;
    x0 = x4; x1 = x5; x2 = x6; x3 = x7; x4 = x8; x5 = x9;
  }
}
INL void dw5(const float *w, float b, const float *x, float *y) {
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
  float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
  for (int l = 0; l < 16; l += 4) {
    const float x4 = x[l + 4], x5 = x[l + 5], x6 = x[l + 6], x7 = x[l + 7];
    float a0 = fma3(x0, w0, b), a1 = fma3(x1, w0, b), a2 = fma3(x2, w0, b), a3 = fma3(x3, w0, b);
    a0 = fma3(x1, w1, a0); a1 = fma3(x2, w1, a1); a2 = fma3(x3, w1, a2); a3 = fma3(x4, w1, a3);
    a0 = fma3(x2, w2, a0); a1 = fma3(x3, w2, a1); a2 = fma3(x4, w2, a2); a3 = fma3(x5, w2, a3);
    a0 = fma3(x3, w3, a0); a1 = fma3(x4, w3, a1); a2 = fma3(x5, w3, a2); a3 = fma3(x6, w3, a3);
    a0 = fma3(x4, w4, a0); a1 = fma3(x5, w4, a1); a2 = fma3(x6, w4, a2); a3 = fma3(x7, w4, a3);
    y[l] = a0; y[l + 1] = a1; y[l + 2] = a2; y[l + 3] = a3;
    x0 = x4; x1 = x5; x2 = x6; x3 = x7;
  }
}
// K = 0: the values themselves, where they lie
INL const float *preRow(const Pre &j, int k, int c, int &ys) {
  if (j.b->K) { ys = 16; return j.tmp + 16 * c; }
  ys = j.is; return j.in + (size_t)c * j.is + j.t0 + 16 * k;
}
static void preSums(Pre &j, int k, int h) {
  const Blk &b = *j.b;
  const int c0 = h ? b.C / 2 : 0, c1 = h ? b.C : b.C / 2;
  const float *x = j.in + j.t0 + 16 * k;
  if (b.K == 7) for (int c = c0; c < c1; ++c) dw7(b.dw + 7 * c, b.db[c], x + (size_t)c * j.is, j.tmp + 16 * c);
  else if (b.K == 5) for (int c = c0; c < c1; ++c) dw5(b.dw + 5 * c, b.db[c], x + (size_t)c * j.is, j.tmp + 16 * c);
  int ys; const float *y0 = preRow(j, k, c0, ys);
  for (int l = 0; l < 16; l += 4) {
    const float *y = y0 + l;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    for (int c = c0; c < c1; ++c, y += ys) {
      const float v0 = y[0], v1 = y[1], v2 = y[2], v3 = y[3];
      s0 += v0; s1 += v1; s2 += v2; s3 += v3;
      q0 = fma3(v0, v0, q0); q1 = fma3(v1, v1, q1); q2 = fma3(v2, v2, q2); q3 = fma3(v3, v3, q3);
    }
    float *o = j.sum[k][h] + 2 * l;
    o[0] = s0; o[1] = s1; o[2] = s2; o[3] = s3; o[4] = q0; o[5] = q1; o[6] = q2; o[7] = q3;
  }
}
static void preTo8(Pre &j, int k, int h) {
  const Blk &b = *j.b;
  const int c0 = h ? b.C / 2 : 0, c1 = h ? b.C : b.C / 2;
  const float g = 1.0f / (float)b.C;
  int ys; const float *y0 = preRow(j, k, c0, ys);
  for (int l = 0; l < 16; l += 4) {
    float a[4], o[4];                             // normed value = y * a + o
    const float *s0 = j.sum[k][0] + 2 * l, *s1 = j.sum[k][1] + 2 * l;
    for (int i = 0; i < 4; ++i) {
      const float mu = (s0[i] + s1[i]) * g, v = fma3(-mu, mu, (s0[4 + i] + s1[4 + i]) * g);
      a[i] = 1.0f / fsq((v > 0.0f ? v : 0.0f) + 1e-5f); o[i] = -mu * a[i];
    }
    const float a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], o0 = o[0], o1 = o[1], o2 = o[2], o3 = o[3];
    const float *y = y0 + l;
    int8_t *z = j.z + ((size_t)k * b.C + c0) * 16 + l;
    for (int c = c0; c < c1; ++c, y += ys, z += 16) {
      const float kk = b.in.k[c], oo = b.in.o[c];
      const float v0 = fma3(fma3(y[0], a0, o0), kk, oo), v1 = fma3(fma3(y[1], a1, o1), kk, oo);
      const float v2 = fma3(fma3(y[2], a2, o2), kk, oo), v3 = fma3(fma3(y[3], a3, o3), kk, oo);
      z[0] = q8(v0); z[1] = q8(v1); z[2] = q8(v2); z[3] = q8(v3);
    }
  }
}
static void prepare(Pre &j) {
  Timer t(E2_PRE);
  for (int k = 0; k < j.nt; ++k) { preSums(j, k, 0); preSums(j, k, 1); preTo8(j, k, 0); preTo8(j, k, 1); }
}

// GELU by table, in place, row by row behind the product
struct Gelu { const Blk *b; int8_t *v; int nt; };
INL void geluRow(const Gelu &j, int h) {
  const int8_t *g = M.gelu + 256 * j.b->ti[h];
  int8_t *d = j.v + 16 * h;
  for (int k = 0; k < j.nt; ++k, d += (size_t)j.b->H * 16)
    for (int l = 0; l < 16; l += 4) {
      const int8_t a0 = g[(uint8_t)d[l]], a1 = g[(uint8_t)d[l + 1]], a2 = g[(uint8_t)d[l + 2]], a3 = g[(uint8_t)d[l + 3]];
      d[l] = a0; d[l + 1] = a1; d[l + 2] = a2; d[l + 3] = a3;
    }
}

// which tiles of 16 steps from `from` on have a step of the message (0 .. T-1) in them
INL void tilesIn(int from, int tiles, int T, int &first, int &last) {
  first = from < 0 ? imin(-from / 16, tiles) : 0;
  last = T <= from ? 0 : imin(tiles, (T - from + 15) / 16);
  if (last < first) last = first;
}

// in: [C][is], the first column is K / 2 steps before the first output step; out: [C][os] (not the same memory).
// n output steps (a multiple of 16), the first one is step `from` of a message of T steps; those outside of it become 0.
static void block(const Blk &b, const float *in, int is, float *out, int os, int n, int from, int T) {
  const int C = b.C, H = b.H, half = b.K / 2;
  int first, last;
  tilesIn(from, n / 16, T, first, last);
  for (int c = 0; c < C; ++c) {
    float *o = out + (size_t)c * os;
    if (first > 0) memset(o, 0, sizeof(float) * 16 * first);
    if (last < n / 16) memset(o + 16 * last, 0, sizeof(float) * (n - 16 * last));
  }
  if (last <= first) return;
  const int tiles = last - first;
  const size_t tmpB = (size_t)C * 64, zB = (size_t)C * 16, vB = (size_t)H * 16;
  // The weights are read once per batch of tiles, so the fewer batches the better. With one, what preparing needs (tmp) can lie
  // where the hidden values come later; with more, two prepared batches take turns.
  const size_t all = gArenaAll;                   // no FFT is under way during matrix products: its scratch is free too
  auto takes = [&](int nt, int lots) { return nt * (lots * zB + vB) + (lots > 1 ? tmpB : tmpB > nt * vB ? tmpB - nt * vB : 0); };
  int NT = tiles;
  if (NT > 10 || takes(NT, 1) > all) for (NT = imin(10, (tiles + 1) / 2); NT > 1 && takes(NT, 2) > all;) --NT;
  const int batches = (tiles + NT - 1) / NT;
  NT = (tiles + batches - 1) / batches;
  int8_t *zb[2], *v;
  zb[0] = gArena; zb[1] = batches > 1 ? zb[0] + NT * zB : nullptr; v = zb[0] + NT * (batches > 1 ? 2 : 1) * zB;
  float *tmp = (float *)(batches > 1 ? v + NT * vB : v);
  static Pre pj[2];
  for (int i = 0; i < 2; ++i) { pj[i].b = &b; pj[i].in = in; pj[i].is = is; pj[i].z = zb[i]; pj[i].tmp = tmp; }
  pj[0].t0 = 16 * first; pj[0].nt = imin(NT, tiles);
  prepare(pj[0]);
  for (int a = 0; a < batches; ++a) {
    const int tb = first + a * NT, nt = imin(NT, last - tb);
    const bool more = a + 1 < batches;
    const int8_t *z = zb[a & 1];
    {
      Timer t(E2_HIDDEN);
      const Gelu gj{&b, v, nt};
      for (int h = 0; h < H; ++h) {
        E2_DOTQ(b.A + (size_t)h * C, z, (uint32_t)C >> 4, (uint32_t)nt, v + 16 * h, b.sh[h], b.B[h], (uint32_t)vB);
        geluRow(gj, h);
      }
      e2Macs += (double)H * C * 16 * nt;
    }
    if (more) {
      Pre &p = pj[(a + 1) & 1];
      p.t0 = 16 * (tb + NT); p.nt = imin(NT, last - tb - NT);
      prepare(p);
    }
    {
      Timer t(E2_BACK);
      const float *r = b.Q.r, *bb = b.Q.b;
      product(b.Q, v, nt, [&](int c, int k, const int32_t *acc) __attribute__((always_inline)) {
        const int t0 = 16 * (tb + k);
        const float *x = in + (size_t)c * is + half + t0;
        float *o = out + (size_t)c * os + t0;
        const float rc = r[c], bc = bb[c];
        for (int l = 0; l < 16; l += 4) {
          const float a0 = (float)acc[l], a1 = (float)acc[l + 1], a2 = (float)acc[l + 2], a3 = (float)acc[l + 3];
          const float x0 = x[l] + bc, x1 = x[l + 1] + bc, x2 = x[l + 2] + bc, x3 = x[l + 3] + bc;
          o[l] = fma3(a0, rc, x0); o[l + 1] = fma3(a1, rc, x1); o[l + 2] = fma3(a2, rc, x2); o[l + 3] = fma3(a3, rc, x3);
        }
      });
    }
  }
  // the steps of the first and the last tile that are outside of the message
  if (from + 16 * first < 0 || from + 16 * last > T)
    for (int c = 0; c < C; ++c) {
      float *o = out + (size_t)c * os;
      for (int t = 16 * first; from + t < 0; ++t) o[t] = 0;
      for (int t = imax(T - from, 0); t < 16 * last; ++t) o[t] = 0;
    }
}
// the values of C channels for nt tiles, normed and in 8 bits: z is [tile][channel][16]
static void norm8(const Blk &b, const float *x, int stride, int nt, int8_t *z) {
  static Pre j;
  for (int k = 0; k < nt; k += 10) {
    j.b = &b; j.in = x; j.is = stride; j.t0 = 16 * k; j.nt = imin(10, nt - k); j.z = z + (size_t)k * b.C * 16; j.tmp = nullptr;
    prepare(j);
  }
}

// ---------------------------------------------------------------- one message
static void *zalloc(size_t n) { void *p = e2Alloc(n); if (p) memset(p, 0, n); return p; }
#include "e2_odds.inl"
#include "e2_colour.inl"
static bool e2Receiving();
#include "e2_arrive.inl"

enum {
  ENDLESS = 1 << 20,                              // packets of a message whose end is not known yet
  AHEAD = PK + 11,                                // packets that must be there from the start of a piece on
  MAXWIN = 6 + S0 + 10,                           // columns of a window: history + one piece
  SW = 4 + 32, Z5 = 2 + 16 + 14,                  // the same for the first layers; their output in 8 bits
  P_LAG = 15, P_HIST = 24,                        // p: window starts at slow frame 80 n - 15 - 24
  E_HIST = 160,                                   // e, vo: window starts at fast frame 160 n - 35 - 160
  ZC_HIST = 25 + 7, ZC = ZC_HIST + S0 + 16,       // zc: starts at 160 n - 35 - 32
  EXC_HIST = 192 + 64, EXC = EXC_HIST + E2_PIECE, // excitation: starts at 10240 n - 3424 - 256
  PART_HIST = 416 + 32, PART = PART_HIST + E2_PIECE + 448 + 64,   // parts: starts at 10240 n - 3616 - 448
  RING = 128, SPEC = 4 * BINS + 4,                // raw spectra of pulses and noise
  ES = 41,                                        // averaged spectra: from fast frame 160 n - 56 on
  SYN_HIST = 448,
  ROWS = (5 * BINS + 15) & ~15,                   // numbers the finisher gives per slow frame
};
struct Msg {
  bool on = false, tornStart = false, tornEnd = false;           // a message is open; its start, its end got lost
  Equal *eq = nullptr;                            // the equaliser for radio packets with balance bytes
  int K = ENDLESS, have = 0, n = 0;               // packets, those there so far, pieces done
  int T1 = 5 * ENDLESS, T0 = 10 * ENDLESS, out = 0;              // slow and fast frames, samples given out
  uint32_t seed = 0, phase = 0;
  uint8_t *mem = nullptr;                         // all of the below
  Pack *ring = nullptr;                           // packet k at k % PACKS
  float *q[2] = {nullptr, nullptr}, *hq = nullptr;               // first layers: [C2][SW], history of each block's input
  float *avg = nullptr, *said = nullptr;          // the voice: sum of its values, what that adds to every packet
  float heard = 0;                                // weight of that sum
  int8_t *z5 = nullptr;                           // [C2][Z5]: packets 16 n - 1 .. 16 n + 16, as input of "up"
  float *win[2] = {nullptr, nullptr};             // [channels][MAXWIN]
  float *h1 = nullptr, *h0 = nullptr, *hf = nullptr;   // history of each block's input
  int8_t *zu = nullptr;                           // [C1][2 + S1 + 14]
  int8_t *zc = nullptr;                           // [C0][ZC]: reader's output from fast frame 160 n - 60 on
  float *p = nullptr;                             // log2(f0 / 180) with bends, window of slow frames
  float *e = nullptr, *vo = nullptr;              // spectrum and voice share per fast frame, windows
  float *exc = nullptr;                           // pulses, noise: 2 x EXC
  float *part = nullptr;                          // the coloured pulses and noise: 2 x PART
  float *spec = nullptr;                          // ring of raw spectra for the finisher's way back
  float *es = nullptr;                            // the spectrum averaged over time, at every 4th fast frame, [ES][nenv]
  float *ola = nullptr;                           // output being put together
  float *o = nullptr;                             // the finisher's numbers for 16 frames, if the arena has no room for them
};
static Msg S;
static bool e2Receiving() { return S.on; }
int e2Equal = 1;

// gives every buffer its place behind mem -> bytes in all
static size_t places(Msg &s, uint8_t *mem) {
  const size_t C2 = M.b2[0].C, C1 = M.b1[0].C, C0 = M.b0.C, CF = M.fin[0].C, big = imax(imax((int)C1, (int)C0), (int)CF);
  size_t at = 0;
  auto put = [&](auto *&p, size_t n) { p = (typename std::remove_reference<decltype(p)>::type)(mem ? mem + at : nullptr); at += (n * sizeof *p + 15) & ~(size_t)15; };
  put(s.ring, PACKS);
  if (CO.ok) put(s.eq, 1);
  put(s.q[0], C2 * SW); put(s.q[1], C2 * SW); put(s.hq, 4 * C2 * 4); put(s.avg, C2); put(s.said, C2); put(s.z5, C2 * Z5);
  put(s.win[0], big * MAXWIN); put(s.win[1], big * MAXWIN); put(s.h1, 5 * C1 * 6); put(s.h0, C0 * 6); put(s.hf, 6 * CF * 6);
  put(s.zu, C1 * (2 + S1 + 14)); put(s.zc, C0 * ZC); put(s.p, P_HIST + S1); put(s.e, M.nenv * (E_HIST + S0)); put(s.vo, M.nvoi * (E_HIST + S0));
  put(s.exc, 2 * EXC); put(s.part, 2 * PART); put(s.spec, SPEC * RING); put(s.es, ES * M.nenv); put(s.ola, E2_PIECE + SYN_HIST);
  if (gArenaBytes < 5 * CF * 16 + sizeof(float) * (1408 + 16 * ROWS)) put(s.o, 16 * ROWS);
  return at;
}
void e2End() {
  if (S.mem) e2Free(S.mem);
  S = Msg();
  arrivalsDrop();
}
bool e2Open(uint32_t seed) {
  e2End();
  if (!M.ok) return false;
  for (int64_t &u : e2Us) u = 0;
  e2Macs = 0; e2Lost = 0;
  Msg &s = S;
  s.mem = (uint8_t *)zalloc(places(s, nullptr));
  A.g = O.ok ? (Odds *)zalloc(sizeof(Odds)) : nullptr;
  if (!s.mem || (O.ok && !A.g)) { e2End(); e2Log("! out of memory for a message\n"); return false; }
  places(s, s.mem);
  if (s.eq) *s.eq = Equal();
  const int C2 = M.b2[0].C, C1 = M.b1[0].C;
  for (int c = 0; c < C2; ++c) memset(s.z5 + (size_t)c * Z5, q8(M.upI.o[c]), Z5);
  for (int c = 0; c < C1; ++c) memset(s.zu + (size_t)c * (2 + S1 + 14), q8(M.up2I.o[c]), 2 + S1 + 14);
  s.seed = seed ? seed : 1;
  s.on = true;
  return true;
}
bool e2Begin(const uint8_t *pk, int K, uint32_t seed) {
  return K > 0 && e2Open(seed) && post(pk, K * e2PacketBytes(), 0, K, true, true, nullptr);
}

// log2(f0 / 180) as it was sent, for a slow frame: straight lines between the middles of the packets
static float lineAt(int t) {
  const int k = t < 2 ? 0 : imin((t - 2) / 5, S.K - 1);
  const float g = t < 2 ? 0.0f : (float)imin(t - 2 - 5 * k, 5) * 0.2f;
  const float y0 = S.ring[k & (PACKS - 1)].pitch, y1 = S.ring[imin(k + 1, S.K - 1) & (PACKS - 1)].pitch;
  return fma3(fma3(y1 - y0, g, y0), M.line1, M.line0);
}

// PC only: columns of a tensor that belong to the message
static void tapCols(const char *what, const float *x, int stride, int C, int from, int n, int T) {
  if (!e2Tap) return;
  float v[5 * BINS];
  for (int t = 0; t < n; ++t)
    if (from + t >= 0 && from + t < T) {
      for (int c = 0; c < C; ++c) v[c] = x[(size_t)c * stride + t];
      e2Tap(what, from + t, v, C);
    }
}

// the last frames of a block's input wait for the next piece
template <int H = 6, int STRIDE = MAXWIN> static void history(float *win, float *hist, int C, int n) {
  for (int c = 0; c < C; ++c) {
    float *w = win + (size_t)c * STRIDE, *h = hist + H * c;
    float t[H];
    memcpy(t, w + n, sizeof t);                   // not read before: the new history
    memcpy(w, h, sizeof t);
    memcpy(h, t, sizeof t);
  }
}

// ---------------------------------------------------------------- first layers
static void zeroOutside(float *x, int C, int stride, int from, int n, int T) {      // columns 0..n-1 are the steps from..
  if (from >= 0 && from + n <= T) return;
  for (int c = 0; c < C; ++c)
    for (int t = 0; t < n; ++t) if (from + t < 0 || from + t >= T) x[(size_t)c * stride + t] = 0;
}
// rows o0 .. o1-1 of what the average voice adds: voiceW x mean + voiceB
static void voiceRows(void *arg, int o0, int o1) {
  const float *mean = (const float *)arg, *W = M.voiceW; const int C = M.b2[0].C;
  for (int o = o0; o < o1; o += 4) {
    const float *w = W + (size_t)o * C;
    float a0 = M.voiceB[o], a1 = M.voiceB[o + 1], a2 = M.voiceB[o + 2], a3 = M.voiceB[o + 3];
    for (int c = 0; c < C; ++c) {
      const float x = mean[c];
      a0 = fma3(w[c], x, a0); a1 = fma3(w[C + c], x, a1); a2 = fma3(w[2 * C + c], x, a2); a3 = fma3(w[3 * C + c], x, a3);
    }
    S.said[o] = a0; S.said[o + 1] = a1; S.said[o + 2] = a2; S.said[o + 3] = a3;
  }
}
// x: [C2][SW], the steps `from` .. from + steps - 1. The average over the voice so far goes to each of them.
static void averageVoice(float *x, int from, int steps) {
  Msg &s = S;
  const int C2 = M.b2[0].C, t0 = imax(0, -from), t1 = imin(steps, s.K - from);
  bool news = false;
  for (int t = t0; t < t1; ++t) {
    if (s.ring[(from + t) & (PACKS - 1)].hole) continue;                                // nobody said that
    float v = M.vw[C2];
    for (int c = 0; c < C2; ++c) v = fma3(M.vw[c], x[(size_t)c * SW + t], v);
    v = sigm(v); s.heard += v; news = true;
    for (int c = 0; c < C2; ++c) s.avg[c] = fma3(v, x[(size_t)c * SW + t], s.avg[c]);
  }
  if (news) {
    float *mean = (float *)gArena;
    const float g = 1.0f / (s.heard > 1e-3f ? s.heard : 1e-3f);
    for (int c = 0; c < C2; ++c) mean[c] = s.avg[c] * g;
    split2(voiceRows, mean, (C2 / 2) & ~3, C2);
  }
  for (int c = 0; c < C2; ++c) for (int t = t0; t < t1; ++t) x[(size_t)c * SW + t] += s.said[c];
}
// Words and their neighbours, 25 steps per second: the next 16 packets of it, for piece n, the first time 32. Each of the
// five layers looks 2 packets ahead, so the first one runs 8 packets in front of the last.
static void firstLayers(int n) {
  Msg &s = S;
  const int C2 = M.b2[0].C, W = M.words, steps = n ? 16 : 32;
  int at = PK * n + 9 + 16 - steps;
  float *cur = s.q[0], *nxt = s.q[1];
  {
    Timer timer(E2_PROD);
    int8_t zq[8 * MAXW][48];
    for (int t = 0; t < steps + 4; ++t) {
      const int k = at - 2 + t; const Pack *p = k >= 0 && k < s.K ? s.ring + (k & (PACKS - 1)) : nullptr;
      for (int g = 0; g < W; ++g) {
        const float *a = p ? M.cb + ((size_t)g * 256 + p->w[0][g]) * 8 : nullptr, *b = p ? M.cb + ((size_t)g * 256 + p->w[1][g]) * 8 : nullptr;
        for (int d = 0; d < 8; ++d) {
          const float kk = M.preI.k[8 * g + d], o = M.preI.o[8 * g + d];
          zq[8 * g + d][t] = q8(!p ? o : fma3(p->hole ? fma3(b[d] - a[d], p->u, a[d]) : a[d], kk, o));
        }
      }
    }
    for (int k = 0; k < steps / 16; ++k) gather(gArena + (size_t)k * M.pre.Cp * 16, zq[0] + 16 * k, 48, 8 * W, 5, 1, M.pre.Cp);
    product(M.pre, gArena, steps / 16, [&](int o, int k, const int32_t *acc) {
      float *d = cur + (size_t)o * SW + 4 + 16 * k;
      for (int l = 0; l < 16; ++l) d[l] = fma3((float)acc[l], M.pre.r[o], M.pre.b[o]);
    });
    zeroOutside(cur + 4, C2, SW, at, steps, s.K);
  }
  tapCols("pre", cur + 4, SW, C2, at, steps, s.K);
  for (int i = 0; i < 4; ++i) {
    history<4, SW>(cur, s.hq + (size_t)i * C2 * 4, C2, steps);
    at -= 2;
    block(M.b2[i], cur, SW, nxt + 4, SW, steps, at, s.K);
    float *t = cur; cur = nxt; nxt = t;
    if (i == 1) averageVoice(cur + 4, at, steps);
  }
  tapCols("b2", cur + 4, SW, C2, at, steps, s.K);
  for (int c = 0; c < C2; ++c) {                  // at = 16 n + 17 - steps; only the last 18 packets are wanted
    int8_t *z = s.z5 + (size_t)c * Z5;
    const float *x = cur + (size_t)c * SW + 4 + steps - 16, k = M.upI.k[c], o = M.upI.o[c];
    if (steps > 16) { z[0] = q8(fma3(x[-2], k, o)); z[1] = q8(fma3(x[-1], k, o)); } else { z[0] = z[16]; z[1] = z[17]; }
    for (int l = 0; l < 16; ++l) z[2 + l] = q8(fma3(x[l], k, o));
  }
}

// ---------------------------------------------------------------- first voice
INL uint32_t rnd(uint32_t &x) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; }
struct ExcJob { int from, to; };                  // samples
static void noiseJob(void *arg, int, int) {
  const ExcJob &j = *(const ExcJob *)arg;
  float *n = S.exc + EXC + EXC_HIST;
  for (int t = j.from; t < j.to; ++t) {
    if (t < 0 || t >= 640 * S.K) { n[t - j.from] = 0; continue; }
    const uint32_t r = rnd(S.seed);
    const int v = (int)((r & 255) + ((r >> 8) & 255) + ((r >> 16) & 255) + (r >> 24)) - 510;
    n[t - j.from] = (float)v * 6.76586e-3f;        // four dice: close enough to a bell curve, power 1
  }
}
// overtones 1..n of equal strength, n = 7900 / f, the last one fading in; as loud per Hz as noise of power 1
static void pulseJob(void *arg, int, int) {
  const ExcJob &j = *(const ExcJob *)arg;
  float *e = S.exc + EXC_HIST;
  const int p0 = S1 * S.n - P_LAG - P_HIST;       // slow frame of S.p[0]
  auto f0 = [&](int t) { return 180.0f * fexp(0.693147180559945f * S.p[imin(imax(t, 0), S.T1 - 1) - p0]); };
  float f = 0, q = 1;
  for (int t = j.from; t < j.to; ++t) {
    if (t < 0 || t >= 640 * S.K) { e[t - j.from] = 0; continue; }
    const int at = t - 64, i = at >= 0 ? at >> 7 : -1, in = at - 128 * i;          // between the middles of frames i and i + 1
    if (in == 0 || t == j.from || t == 0) {
      const float a = f0(i), b = f0(i + 1);
      const float l = fexp(((float)in + 0.5f) * 0.0078125f * 0.693147180559945f * (S.p[imin(imax(i + 1, 0), S.T1 - 1) - p0] - S.p[imin(imax(i, 0), S.T1 - 1) - p0]));
      f = a * l;
      q = fexp(0.0078125f * 0.693147180559945f * (S.p[imin(imax(i + 1, 0), S.T1 - 1) - p0] - S.p[imin(imax(i, 0), S.T1 - 1) - p0]));
      (void)b;
    }
    S.phase += (uint32_t)(f * 268435.456f);
    const uint32_t ph = S.phase, half = ph >> 1;
    const float n = 7900.0f / f;
    const int K = (int)n;
    const float s = sinU(half);
    float d;
    if (s < 1e-3f && s > -1e-3f) d = (float)K;
    else d = sinU((uint32_t)(2 * K + 1) * half) / (2.0f * s) - 0.5f;
    e[t - j.from] = fma3(n - (float)K, cosU((uint32_t)(K + 1) * ph), d) * 2.0f * fsq(f * 6.25e-5f);
    f *= q;
  }
}

// sound spectra for two frames at once: frame A in the real, frame B in the imaginary part. With Z the transform of
// A + i B:  A[b] = (Z[b] + conj Z[-b]) / 2,  B[b] = (Z[b] - conj Z[-b]) / 2i;  and backwards Y[b] = A[b] + i B[b].

// for grid points a .. b-1 (every 4th fast frame): the spectrum averaged over `calm` frames
struct CalmJob { int g0; };
static void calmJob(void *arg, int a, int b) {
  const int e0 = S0 * S.n - 35 - E_HIST, g0 = ((const CalmJob *)arg)->g0;
  const float *row[256];
  for (int g = a; g < b; ++g) {
    const int f = 4 * (g0 + g);
    if (f - 3 >= S.T0 || f + 3 < 0) continue;     // no frame next to it
    for (int k = 0; k < M.calm; ++k) row[k] = S.e + (size_t)(imin(imax(f - gPast + k, 0), S.T0 - 1) - e0) * M.nenv;
    float *o = S.es + (size_t)g * M.nenv;
    for (int c = 0; c < M.nenv; c += 8) {
      float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
      for (int k = 0; k < M.calm; ++k) {
        const float *q = row[k] + c, w = gCalm[k];
        v0 = fma3(q[0], w, v0); v1 = fma3(q[1], w, v1); v2 = fma3(q[2], w, v2); v3 = fma3(q[3], w, v3);
        v4 = fma3(q[4], w, v4); v5 = fma3(q[5], w, v5); v6 = fma3(q[6], w, v6); v7 = fma3(q[7], w, v7);
      }
      o[c] = v0; o[c + 1] = v1; o[c + 2] = v2; o[c + 3] = v3; o[c + 4] = v4; o[c + 5] = v5; o[c + 6] = v6; o[c + 7] = v7;
    }
  }
}
// a *= root of the voice's (part 0) or the noise's share (part 1) of the power
INL void shares(const float *vo, int part, float *a) {
  float v[32];
  for (int k = 0; k < M.nvoi; ++k) v[k] = sigm(vo[k]);
  for (int i = 0; i < gVoi.n; ++i) {
    const Segs::Seg &g = gVoi.s[i];
    const float v0 = v[g.k], d = v[g.k + 1] - v0;
    float x = fma3(g.g0, d, v0), dx = g.dg * d;
    if (part) { x = 1.0f - x; dx = -dx; }
    float *p = a + g.b;
    for (int j = 0; j < g.c; ++j) { p[j] *= fsq((x > 0.0f ? x : 0.0f) + 1e-5f); x += dx; }
  }
}
// 16 fast frames of the pulses (part 0) or of the noise (part 1); ph: their phases in turns, [bin][16]
struct VoiceJob { int i0; const float *ph[2]; };
static void voiceJob(void *arg, int part, int) {
  const VoiceJob &j = *(const VoiceJob *)arg;
  float *x = gScratch[part], *y = x + 1024, *gain[2] = {y + 1024, y + 1284};
  const int e0 = S0 * S.n - 35 - E_HIST, x0 = E2_PIECE * S.n - 3424 - EXC_HIST, p0 = E2_PIECE * S.n - 3616 - PART_HIST;
  const float *w = part ? gHann128 : gHann256;
  for (int m = 0; m < 16; m += 2) {
    const int i = j.i0 + m;
    if (i + 1 < 0 || i >= S.T0) continue;
    for (int q = 0; q < 2; ++q) {
      if (i + q < 0 || i + q >= S.T0) { memset(gain[q], 0, sizeof(float) * BINS); continue; }
      ampl(S.e + (size_t)(i + q - e0) * M.nenv, 1.0f, 0.25f / NFFT, gain[q]);
      shares(S.vo + (size_t)(i + q - e0) * M.nvoi, part, gain[q]);
    }
    const float *s = S.exc + part * EXC + (64 * i - 96 - x0);
    if (part) { memset(x, 0, sizeof(float) * 128); memset(x + 384, 0, sizeof(float) * 128); }
    for (int t = part ? 64 : 0; t < (part ? 192 : 256); ++t) {
      const float ww = w[t];
      x[2 * t] = s[t] * ww; x[2 * t + 1] = s[t + 64] * ww;
    }
    cfft512<false, true>(x, y);
    const float *ph = j.ph[part] + m, *gA = gain[0], *gB = gain[1];
    for (int b = 0; b < BINS; ++b, ph += 16) {
      const int c = (NFFT - b) & (NFFT - 1);
      const float zr = y[2 * b], zi = y[2 * b + 1], wr = y[2 * c], wi = y[2 * c + 1];
      const float ar = zr + wr, ai = zi - wi, br = zi + wi, bi = wr - zr;
      float as, ac, bs, bc;
      sct(ph[0], as, ac); sct(ph[1], bs, bc);
      const float ga = gA[b], gb = gB[b];
      ac *= ga; as *= ga; bc *= gb; bs *= gb;
      const float pr = fma3(ar, ac, -(ai * as)), pi = fma3(ar, as, ai * ac);
      const float qr = fma3(br, bc, -(bi * bs)), qi = fma3(br, bs, bi * bc);
      x[2 * b] = pr - qi; x[2 * b + 1] = pi + qr;
      x[2 * c] = pr + qi; x[2 * c + 1] = qr - pi;
    }
    cfft512<true, false>(x, y);
    float *o = S.part + part * PART + (64 * i - 96 - p0);
    for (int t = 0; t < 64; ++t) o[t] += y[2 * t];
    for (int t = 64; t < 512; ++t) o[t] += y[2 * t] + y[2 * t - 127];
    for (int t = 512; t < 576; ++t) o[t] += y[2 * t - 127];
  }
}

// ---------------------------------------------------------------- finisher's spectra
INL void meanE(int m, float *h) {                 // slow frame m: the mean of its two fast ones
  const float *a = S.e + (size_t)(2 * m - (S0 * S.n - 35 - E_HIST)) * M.nenv, *b = a + M.nenv;
  for (int k = 0; k < M.nenv; ++k) h[k] = 0.5f * (a[k] + b[k]);
}
struct SpecJob { int m0; int8_t *z; const float *o; float *mine; const float *gain; float *lev; };   // gain, lev: the equaliser's factors, the bands' energy [2][CB]
// 16 slow frames of the pulses (part 0) or the noise (part 1) -> raw spectra, and relative to the smooth one in 8 bits
static void analyse(void *arg, int part, int) {
  const SpecJob &j = *(const SpecJob *)arg;
  float *x = gScratch[part], *y = x + 1024, *inv[2] = {y + 1024, y + 1284}, h[64];
  const int p0 = E2_PIECE * S.n - 3616 - PART_HIST;
  const float *kr = M.inpI.k + part * 2 * BINS, *ki = kr + BINS, *lr = M.inpI.o + part * 2 * BINS, *li = lr + BINS;
  for (int m = 0; m < 16; m += 2) {
    const int f = j.m0 + m;
    if (f + 1 < 0 || f >= S.T1) continue;
    const float *s = S.part + part * PART + (128 * f - 192 - p0);
    for (int t = 0; t < NFFT; ++t) { const float ww = gHann512[t] * 0.5f; x[2 * t] = s[t] * ww; x[2 * t + 1] = s[t + 128] * ww; }
    cfft512<false, false>(x, y);
    for (int q = 0; q < 2; ++q) {
      if (f + q < 0 || f + q >= S.T1) continue;
      meanE(f + q, h); ampl(h, -1.0f, 1.0f / M.level, inv[q]);
      const float *g = inv[q];
      float *raw = S.spec + (size_t)((f + q) & (RING - 1)) * SPEC + part * 2 * BINS;
      int8_t *zr = j.z + part * 2 * BINS * 16 + m + q, *zi = zr + 16 * BINS;
      for (int b = 0; b < BINS; ++b) {
        const int c = (NFFT - b) & (NFFT - 1);
        const float zre = y[2 * b], zim = y[2 * b + 1], wre = y[2 * c], wim = y[2 * c + 1];
        const float re = q ? zim + wim : zre + wre, im = q ? wre - zre : zim - wim;
        raw[2 * b] = re; raw[2 * b + 1] = im;
        zr[16 * b] = q8(fma3(re * g[b], kr[b], lr[b])); zi[16 * b] = q8(fma3(im * g[b], ki[b], li[b]));
      }
    }
  }
}
INL float loud(float q) { return fexp(2.0f * ftanh(0.5f * q)); }
// frames 8 h .. 8 h + 7 of 16; o: the finisher's numbers, [16][ROWS]. The second half (h = 1) writes to a place of its own.
static void synthesize(void *arg, int h, int) {
  const SpecJob &j = *(const SpecJob *)arg;
  float *x = gScratch[h], *y = x + 1024, *E = y + 1024, e[64];
  float *out = h ? j.mine : S.ola + (128 * j.m0 - 192 - (E2_PIECE * S.n - 6336));
  if (h) memset(out, 0, sizeof(float) * 1408);
  float *lev = j.lev + h * CB;
  if (j.gain) for (int i = 0; i < CB; ++i) lev[i] = 0;
  for (int m = 0; m < 8; m += 2) {
    const int f = j.m0 + 8 * h + m;
    if (f + 1 < 0 || f >= S.T1) continue;
    memset(x, 0, sizeof(float) * 2 * NFFT);
    for (int q = 0; q < 2; ++q) {
      if (f + q < 0 || f + q >= S.T1) continue;
      meanE(f + q, e); ampl(e, 1.0f, M.level, E);
      const float *raw = S.spec + (size_t)((f + q) & (RING - 1)) * SPEC, *o = j.o + (size_t)(8 * h + m + q) * ROWS;
      int band = -1;
      for (int b = 0; b < BINS; ++b, ++o) {
        const int c = (NFFT - b) & (NFFT - 1);
        const float lg = loud(o[0]), ln = loud(o[4 * BINS]), g = E[b];
        float sn, cs; sc(o[BINS], sn, cs);
        const float pr = raw[2 * b], pi = raw[2 * b + 1], nr = raw[2 * BINS + 2 * b], ni = raw[2 * BINS + 2 * b + 1];
        const float re = fma3(ln, nr, fma3(o[2 * BINS], g, lg * fma3(pr, cs, -(pi * sn))));
        float im = fma3(ln, ni, fma3(o[3 * BINS], g, lg * fma3(pr, sn, pi * cs)));
        if (b == 0 || b == BINS - 1) im = 0;      // has no say there
        float re2 = re;
        if (j.gain) {                             // the equaliser (e2_colour.inl): count the band, then correct it
          while (band < CB && b >= CO.edge[band + 1]) ++band;
          if (band >= 0 && band < CB) lev[band] += fma3(re, re, im * im);
          re2 = re * j.gain[b]; im *= j.gain[b];
        }
        if (!q) { x[2 * b] = re2; x[2 * b + 1] = im; x[2 * c] = re2; x[2 * c + 1] = -im; }
        else if (b == c || !b) { x[2 * b + 1] = re2; }
        else { x[2 * b] -= im; x[2 * b + 1] += re2; x[2 * c] += im; x[2 * c + 1] += re2; }
      }
    }
    cfft512<true, false>(x, y);
    float *d = out + 128 * m;
    for (int t = 0; t < NFFT; ++t) {
      const float ww = gHann512[t] * (1.0f / NFFT);
      d[t] = fma3(y[2 * t], ww, d[t]); d[t + 128] = fma3(y[2 * t + 1], ww, d[t + 128]);
    }
  }
}

// ---------------------------------------------------------------- one piece
// how loud sample p (in packet k) of a bridge is: it falls away within 0.12 s from both ends of the hole
static float quiet(const Pack &k, int p) {
  const int i = k.in * 640 + p % 640, d = imin(i, k.hole * 640 - 1 - i);
  float sn, cs; sct(d < 1920 ? (float)d * (0.25f / 1920) : 0.25f, sn, cs);
  return d < 1920 ? cs : 0.0f;
}
static int piece(float *out) {
  Msg &s = S;
  const int total = 640 * s.K, C1 = M.b1[0].C, C0 = M.b0.C, CF = M.fin[0].C, n = s.n;
  const int64_t tAll = e2Micros();
  int64_t before = 0;
  for (int64_t u : e2Us) before += u;
  if (PK * n < s.K) firstLayers(n);

  // ---- slow frames 80 n ..: the words spread out in time, plus the pitch
  float *cur = s.win[0], *nxt = s.win[1];
  if (PK * n < s.K) {
    Timer t(E2_PROD);
    gather(gArena, s.z5, Z5, M.upI.C, 3, 1, M.up[0].Cp);
    for (int j = 0; j < 5; ++j)
      product(M.up[j], gArena, 1, [&](int o, int, const int32_t *acc) {
        float *d = cur + (size_t)o * MAXWIN + 6 + j;
        for (int l = 0; l < 16; ++l) d[5 * l] = fma3((float)acc[l], M.up[j].r[o], M.up[j].b[o]);
      });
    const int nt = imin(5, (s.T1 - S1 * n + 15) / 16);
    int8_t zp[9][S1 + 4];                         // the pitch and its octaves, from slow frame 80 n - 2 on
    for (int t = 0; t < S1 + 4; ++t) {
      const int at = S1 * n - 2 + t;
      float f[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
      const bool in = at >= 0 && at < s.T1;
      if (in) { f[0] = lineAt(at); for (int k = 1; k <= 4; ++k) sct(0.25f * (float)k * f[0], f[k], f[4 + k]); }
      for (int c = 0; c < 9; ++c) zp[c][t] = q8(in ? fma3(f[c], M.pitchI.k[c], M.pitchI.o[c]) : M.pitchI.o[c]);
    }
    for (int k = 0; k < nt; ++k) gather(gArena + (size_t)k * M.pitch.Cp * 16, zp[0] + 16 * k, S1 + 4, 9, 5, 1, M.pitch.Cp);
    product(M.pitch, gArena, nt, [&](int o, int k, const int32_t *acc) {
      float *d = cur + (size_t)o * MAXWIN + 6 + 16 * k;
      for (int l = 0; l < 16; ++l) d[l] = fma3((float)acc[l], M.pitch.r[o], d[l] + M.pitch.b[o]);
    });
    zeroOutside(cur + 6, C1, MAXWIN, S1 * n, S1, s.T1);
  } else {
    for (int c = 0; c < C1; ++c) memset(cur + (size_t)c * MAXWIN + 6, 0, sizeof(float) * S1);
  }
  int at = S1 * n;                                // time of the new columns
  tapCols("up", cur + 6, MAXWIN, C1, at, S1, s.T1);
  for (int i = 0; i < 5; ++i) {
    history(cur, s.h1 + (size_t)i * C1 * 6, C1, S1);
    at -= 3;
    block(M.b1[i], cur, MAXWIN, nxt + 6, MAXWIN, S1, at, s.T1);
    float *t = cur; cur = nxt; nxt = t;
  }
  // ---- bends of the pitch, creaks; at = 80 n - 15
  tapCols("b1", cur + 6, MAXWIN, C1, at, S1, s.T1);
  memmove(s.p, s.p + S1, sizeof(float) * P_HIST);
  for (int t = 0; t < S1; ++t) {
    const int f = at + t;
    if (f < 0 || f >= s.T1) { s.p[P_HIST + t] = 0; continue; }
    float b = M.bend[C1], c0 = M.drop[C1], c1 = M.drop[2 * C1 + 1];
    for (int c = 0; c < C1; ++c) {
      const float x = cur[(size_t)c * MAXWIN + 6 + t];
      b = fma3(M.bend[c], x, b); c0 = fma3(M.drop[c], x, c0); c1 = fma3(M.drop[C1 + 1 + c], x, c1);
    }
    float p = fma3(0.12f, ftanh(b), lineAt(f));
    if (c0 > 0.0f) p -= 2.5f * sigm(c1);
    s.p[P_HIST + t] = p;
    if (e2Tap) e2Tap("p", f, &p, 1);
  }
  // ---- fast frames: twice as many, from slow frame 80 n - 16 on
  {
    Timer t(E2_PROD);
    const int zs = 2 + S1 + 14;
    for (int c = 0; c < C1; ++c) {
      int8_t *z = s.zu + (size_t)c * zs;
      z[0] = z[S1]; z[1] = z[S1 + 1];
      const float *x = cur + (size_t)c * MAXWIN + 6, k = M.up2I.k[c], o = M.up2I.o[c];
      for (int l = 0; l < S1; ++l) z[2 + l] = q8(fma3(x[l], k, o));
    }
    int first, last;
    tilesIn(at - 1, 5, s.T1, first, last);
    for (int c = 0; c < C0; ++c) {
      float *d = nxt + (size_t)c * MAXWIN + 6;
      if (first > 0) memset(d, 0, sizeof(float) * 32 * first);
      if (last < 5) memset(d + 32 * last, 0, sizeof(float) * 32 * (5 - last));
    }
    for (int j = 0; j < 2 && last > first; ++j) {
      for (int k = first; k < last; ++k) gather(gArena + (size_t)(k - first) * M.up2[j].Cp * 16, s.zu + 16 * k + j, zs, C1, 2, 1, M.up2[j].Cp);
      product(M.up2[j], gArena, last - first, [&](int o, int k, const int32_t *acc) {
        float *d = nxt + (size_t)o * MAXWIN + 6 + 32 * (first + k) + j;
        for (int l = 0; l < 16; ++l) d[2 * l] = fma3((float)acc[l], M.up2[j].r[o], M.up2[j].b[o]);
      });
    }
  }
  at = 2 * (at - 1);                              // 160 n - 32
  zeroOutside(nxt + 6, C0, MAXWIN, at, S0, s.T0);
  { float *t = cur; cur = nxt; nxt = t; }
  history(cur, s.h0, C0, S0);
  at -= 3;                                        // 160 n - 35
  block(M.b0, cur, MAXWIN, nxt + 6, MAXWIN, S0, at, s.T0);
  { float *t = cur; cur = nxt; nxt = t; }
  // ---- the reader's output in 8 bits; spectrum and voice share from it
  memmove(s.e, s.e + (size_t)S0 * M.nenv, sizeof(float) * E_HIST * M.nenv);
  memmove(s.vo, s.vo + (size_t)S0 * M.nvoi, sizeof(float) * E_HIST * M.nvoi);
  for (int c = 0; c < C0; ++c) memmove(s.zc + (size_t)c * ZC, s.zc + (size_t)c * ZC + S0, ZC_HIST);
  {
    int first, last;
    tilesIn(at, S0 / 16, s.T0, first, last);
    const int nt = last - first;
    if (nt > 0) {
      Timer t(E2_PROD);
      norm8(M.readEnd, cur + 6 + 16 * first, MAXWIN, nt, gArena);
      for (int k = 0; k < nt; ++k)
        for (int c = 0; c < C0; ++c) memcpy(s.zc + (size_t)c * ZC + ZC_HIST + 16 * (first + k), gArena + ((size_t)k * C0 + c) * 16, 16);
      float *e = s.e + (size_t)(E_HIST + 16 * first) * M.nenv, *v = s.vo + (size_t)(E_HIST + 16 * first) * M.nvoi;
      product(M.env, gArena, nt, [&](int o, int k, const int32_t *acc) { for (int l = 0; l < 16; ++l) e[(size_t)(16 * k + l) * M.nenv + o] = fma3((float)acc[l], M.env.r[o], M.env.b[o]); });
      product(M.voi, gArena, nt, [&](int o, int k, const int32_t *acc) { for (int l = 0; l < 16; ++l) v[(size_t)(16 * k + l) * M.nvoi + o] = fma3((float)acc[l], M.voi.r[o], M.voi.b[o]); });
      if (e2Tap)
        for (int l = 0; l < 16 * nt; ++l) {
          const int f = at + 16 * first + l;
          if (f >= 0 && f < s.T0) { e2Tap("e", f, e + l * M.nenv, M.nenv); e2Tap("voi", f, v + l * M.nvoi, M.nvoi); }
        }
    }
  }
  // ---- pulses and noise, coloured
  {
    Timer t(E2_VOICE);
    for (int q = 0; q < 2; ++q) memmove(s.exc + q * EXC, s.exc + q * EXC + E2_PIECE, sizeof(float) * EXC_HIST);
    ExcJob xj{E2_PIECE * n - 3424, E2_PIECE * n - 3424 + E2_PIECE};
    noiseJob(&xj, 0, 0); pulseJob(&xj, 0, 0);
    for (int q = 0; q < 2; ++q) {
      float *p = s.part + q * PART;
      memmove(p, p + E2_PIECE, sizeof(float) * (PART - E2_PIECE));
      memset(p + PART - E2_PIECE, 0, sizeof(float) * E2_PIECE);
    }
    CalmJob cj{40 * n - 14};
    split2(calmJob, &cj, ES / 2, ES);                    // one more would be needed only for frames after the last one
    int first, last;
    tilesIn(S0 * n - 55, 10, s.T0, first, last);
    for (int k = first; k < last; ++k) {
      VoiceJob vj{S0 * n - 55 + 16 * k, {nullptr, nullptr}};
      for (int part = 0; part < 2; ++part) {      // the phases that go with the averaged and with the present spectrum
        float *ph = (float *)(gArena + 2048) + part * 16 * BINS;
        vj.ph[part] = ph;
        for (int l = 0; l < 16; ++l) {
          const int f = imin(imax(vj.i0 + l, 0), s.T0 - 1), g = (f >> 2) - cj.g0;
          const float r = 0.25f * (float)(f & 3), *a = part ? s.e + (size_t)(f - (S0 * n - 35 - E_HIST)) * M.nenv : s.es + (size_t)g * M.nenv;
          for (int b = 0; b < M.nenv; ++b) {
            const float v = part || !(f & 3) ? a[b] : fma3(a[M.nenv + b] - a[b], r, a[b]);
            gArena[16 * b + l] = q8(fma3(v, M.phaseI.k[b], M.phaseI.o[b]));
          }
        }
        product(M.phase, gArena, 1, [&](int o, int, const int32_t *acc) { for (int l = 0; l < 16; ++l) ph[16 * o + l] = fma3((float)acc[l], M.phase.r[o], M.phase.b[o]); });
      }
      voiceJob(&vj, 0, 0); voiceJob(&vj, 1, 0);
    }
  }
  // ---- finisher: its view of the two, slow frames 80 n - 30 ..
  at = S1 * n - 30;
  int first, last;
  tilesIn(at, 5, s.T1, first, last);
  for (int c = 0; c < CF; ++c) memset(cur + (size_t)c * MAXWIN + 6, 0, sizeof(float) * S1);
  if (last > first) {
    const int nt = last - first, per = M.inp.Cp * 16, most = imax(1, imin(nt, (int)(gArenaBytes / (size_t)per)));
    for (int a = 0; a < nt; a += most) {
      const int n2 = imin(most, nt - a);
      {
        Timer t(E2_SPEC);
        for (int k = 0; k < n2; ++k) {
          memset(gArena + (size_t)k * per + 4 * BINS * 16, 0, (size_t)(M.inp.Cp - 4 * BINS) * 16);
          SpecJob sj{at + 16 * (first + a + k), gArena + (size_t)k * per, nullptr, nullptr, nullptr, nullptr};
          analyse(&sj, 0, 0); analyse(&sj, 1, 0);
        }
      }
      Timer t(E2_PROD);
      product(M.inp, gArena, n2, [&](int o, int q, const int32_t *acc) {
        float *d = cur + (size_t)o * MAXWIN + 6 + 16 * (first + a + q);
        for (int l = 0; l < 16; ++l) d[l] = fma3((float)acc[l], M.inp.r[o], M.inp.b[o]);
      });
    }
    Timer t(E2_PROD);
    for (int q = 0; q < nt; ++q)                  // zc starts at fast frame 160 n - 67; slow frame at + i needs 160 n - 60 + 2 i
      gather(gArena + (size_t)q * M.guide.Cp * 16, s.zc + 7 + 32 * (first + q), ZC, C0, 2, 2, M.guide.Cp);
    product(M.guide, gArena, nt, [&](int o, int q, const int32_t *acc) {
      float *d = cur + (size_t)o * MAXWIN + 6 + 16 * (first + q);
      for (int l = 0; l < 16; ++l) d[l] = fma3((float)acc[l], M.guide.r[o], d[l] + M.guide.b[o]);
    });
    zeroOutside(cur + 6, CF, MAXWIN, at, S1, s.T1);
  }
  for (int i = 0; i < 6; ++i) {
    history(cur, s.hf + (size_t)i * CF * 6, CF, S1);
    at -= 3;
    block(M.fin[i], cur, MAXWIN, nxt + 6, MAXWIN, S1, at, s.T1);
    float *t = cur; cur = nxt; nxt = t;
  }
  // ---- what it says about every frequency, and back to sound; at = 80 n - 48
  memmove(s.ola, s.ola + E2_PIECE, sizeof(float) * SYN_HIST);
  memset(s.ola + SYN_HIST, 0, sizeof(float) * E2_PIECE);
  tilesIn(at, 5, s.T1, first, last);
  if (last > first) {
    int8_t *z = gArena; float *mine = (float *)(gArena + (size_t)5 * CF * 16), *o = s.o ? s.o : mine + 1408;
    { Timer t(E2_PROD); norm8(M.finEnd, cur + 6 + 16 * first, MAXWIN, last - first, z); }
    for (int k = first; k < last; ++k) {
      {
        Timer t(E2_PROD);
        product(M.out, z + (size_t)(k - first) * CF * 16, 1, [&](int r, int, const int32_t *acc) {
          float *d = o + r;
          for (int l = 0; l < 16; ++l) d[l * ROWS] = fma3((float)acc[l], M.out.r[r], M.out.b[r]);
        });
      }
      for (int l = 0; e2Tap && l < 16; ++l) if (at + 16 * k + l >= 0 && at + 16 * k + l < s.T1) e2Tap("o", at + 16 * k + l, o + l * ROWS, 5 * BINS);
      Timer t(E2_SPEC);
      Equal *q = s.eq && s.eq->on ? s.eq : nullptr;
      float lev[2 * CB];
      if (q) { const int f = at + 16 * k; const Pack &p = s.ring[(f < 0 ? 0 : imin(f / 5, s.K - 1)) & (PACKS - 1)]; equalBlock(*q, p.col, p.from); }
      SpecJob sj{at + 16 * k, nullptr, o, mine, q ? q->gain : nullptr, lev};
      synthesize(&sj, 0, 0); synthesize(&sj, 1, 0);
      if (q) for (int i = 0; i < CB; ++i) q->a[i] += lev[i] + lev[CB + i];
      float *d = s.ola + (128 * (at + 16 * k + 8) - 192 - (E2_PIECE * n - 6336));
      for (int t2 = 0; t2 < 1408; ++t2) d[t2] += mine[t2];
    }
  }
  int given = 0;
  {
    Timer t(E2_SPEC);
    const int o0 = E2_PIECE * n - 6336;           // sample of ola[0]; the first 10240 are finished
    for (int i = 0; i < E2_PIECE; ++i) {
      const int p = o0 + i;
      if (p < 0 || p >= total) continue;
      float g = 1.0f / 1.5f;                      // the windows add up to 1.5 but for both ends of the message
      if (p < 320 || p >= total - 320) {
        float d = 0;
        for (int m = imax(0, (p - 320) / 128); m < s.T1 && 128 * m - 192 <= p; ++m) {
          const int q = p - 128 * m + 192;
          if (q < 512) d += gHann512[q] * gHann512[q];
        }
        g = 1.0f / d;
        if (s.tornStart && p < 320) g *= (float)p * (1.0f / 320);
        if (s.tornEnd && p >= total - 320) g *= (float)(total - p) * (1.0f / 320);
      }
      const Pack &k = s.ring[(p / 640) & (PACKS - 1)];
      if (k.hole) {
        g *= quiet(k, p);
        if (k.left && p % 640 == 0) { e2Pause = k.left; e2PauseAt = given; }             // BRIDGE is long enough for only one of them in a piece
      }
      out[given++] = s.ola[i] * g;
    }
  }
  if (e2Tap) {
    const int x0 = E2_PIECE * n - 3616 - PART_HIST;
    for (int i = PART_HIST; i < PART_HIST + E2_PIECE; ++i) {        // finished ones: up to 10240 n + 6624
      const int p = x0 + i;
      if (p >= 0 && p < total) { float v[2] = {s.part[i], s.part[PART + i]}; e2Tap("part", p, v, 2); }
    }
  }
  s.out += given; ++s.n;
  int64_t after = 0;
  for (int64_t u : e2Us) after += u;
  e2Us[E2_OTHER] += e2Micros() - tAll - (after - before);
  return given;
}
int e2Next(float *out, bool now) {
  Msg &s = S;
  if (!s.on) return -1;
  static_assert((int)BRIDGE >= (int)PK, "a piece could have two pauses");
  e2Pause = 0;
  collect();
  for (;;) {
    while (s.K == ENDLESS && s.have < PK * s.n + AHEAD) {
      Timer t(E2_UNPACK);
      bool torn;
      const int r = nextPacket(s.ring, s.have, now, torn);
      if (r == LATER) return E2_MORE;
      if (r == HERE) { s.tornStart |= torn; continue; }
      s.K = s.have; s.T1 = 5 * s.K; s.T0 = 10 * s.K; s.tornEnd = torn;
    }
    if (s.out >= 640 * s.K) return 0;
    if (s.eq && !s.n) s.eq->on = e2Equal && s.ring[0].tinted;       // a message has the balance bytes in all its radio packets or in none
    const int given = piece(out);
    if (given) return given;
  }
}

// ---------------------------------------------------------------- kernel check
bool e2CheckKernels() {                            // a port with its own vector kernels compares them with the plain C ones here
  return true;
}

#include "e2_filter.inl"
#include "e2_sender.inl"
