// Ember voice codec. Copyright (c) 2026 LowMesh LLC.
// SPDX-License-Identifier: CC-BY-NC-4.0
// Radio packets (part of e2_engine.cpp, see e2_engine.h): a small network guesses the next byte from those before it in the
// same radio packet, and a range coder spends few bits on what was expected.
//
// Sender and receiver must come to exactly the same odds, be it an ESP32, a phone or a PC: one different digit and the rest
// of a radio packet is noise. So there is no float in here, only 8-bit products, tables that come with the model file and
// shifts (>> of a negative number rounds down, as every compiler we use does).
//
// A radio packet: 3 bytes, then the coded bytes; each one reads alone.
//   byte 0   model number (4 bits), 1 bit: the last one of the message, 3 highest bits of the start
//   byte 1   start: which codec packet (40 ms) of the message comes first here, modulo 2048
//   byte 2   how many codec packets are inside (1..255)

enum { HEAD = 3, HMAX = 256 };
struct IVec { int R = 0, C = 0; const int8_t *W = nullptr; const int32_t *m = nullptr, *b = nullptr; };  // y = ((W z) * m >> 20) + b; W: [R / 16][C][16]
struct OddsModel {
  bool ok = false;
  int h = 0, mid = 0, n = 0, step = 1, id = 0, eps = 0;
  const int8_t *start = nullptr, *e = nullptr, *i = nullptr;
  const int32_t *em = nullptr, *im = nullptr, *ka = nullptr, *kb = nullptr, *sig = nullptr, *tanh = nullptr, *gelu = nullptr, *two = nullptr;
  IVec wi, wh, a[8], b[8];
};
static OddsModel O;
bool e2CanPack() { return M.known && O.ok; }
static int headBytes(const uint8_t *packet, int bytes);   // bytes in front of the coded ones; 0: not a radio packet of this model
int e2ModelId() { return O.ok ? O.id : 0; }

static void dropOdds() { O = OddsModel(); }
static void rdIVec(File &f, const char *n, IVec &v, int R, int C) {
  char s[40]; int k;
  v.R = R; v.C = C;
  v.W = f.b(cat(s, n, ".W"), k); f.size(s, k, R * C + 64);
  v.m = f.i(cat(s, n, ".m"), R); v.b = f.i(cat(s, n, ".b"), R);
}
static void loadOdds(File f) {
  if (!f.has("o.size")) return;
  OddsModel &o = O;
  const int32_t *z = f.i("o.size", 6);
  if (f.bad) return;
  o.h = z[0]; o.mid = z[1]; o.n = z[2]; o.step = z[3]; o.id = z[4]; o.eps = z[5];
  if (o.n != M.words + 1 || o.n > 8 || (o.h & 15) || (o.mid & 15) || o.h > HMAX || o.mid > HMAX || o.step < 1 || o.id < 1 || o.id > 14) { e2Log("! model file: a guesser the engine does not know\n"); return; }
  const int h = o.h, n = o.n; int k;
  o.start = f.b("o.start", k); f.size("o.start", k, h);
  o.e = f.b("o.e", k); f.size("o.e", k, n * 256 * h); o.em = f.i("o.em", n * 256);
  o.i = f.b("o.i", k); f.size("o.i", k, (n - 1) * 256 * h); o.im = f.i("o.im", (n - 1) * 256);
  o.ka = f.i("o.ka", n); o.kb = f.i("o.kb", n);
  const int32_t *t = f.i("o.tab", 3 * 513 + 256);
  o.sig = t; o.tanh = t + 513; o.gelu = t + 1026; o.two = t + 1539;
  rdIVec(f, "o.wi", o.wi, 3 * h, h); rdIVec(f, "o.wh", o.wh, 3 * h, h);
  for (int q = 0; q < n; ++q) {
    char s[8] = "o.a0"; s[3] = (char)('0' + q);
    rdIVec(f, s, o.a[q], o.mid, h); s[2] = 'b';
    rdIVec(f, s, o.b[q], q ? 256 : r16((255 + o.step) / o.step), o.mid);
  }
  o.ok = !f.bad;
}

// ---------------------------------------------------------------- odds
struct Odds {                                     // what a guesser remembers; one for sending, one for receiving
  int32_t mem[HMAX], s[HMAX], x[HMAX], y[3 * HMAX], w[3 * HMAX];
  uint32_t c[256];                                // how likely each value of the next byte is, 65536 in all
  int8_t z[HMAX];
  int k, N;                                       // which byte of the codec packet; how many values it can have
};
INL int8_t q127(int32_t v) { return (int8_t)(v < -127 ? -127 : v > 127 ? 127 : v); }
INL int32_t look(const int32_t *t, int32_t x) {   // table from -8 to 8, x with 12 fraction bits; straight lines in between
  x = (x < -32768 ? -32768 : x > 32767 ? 32767 : x) + 32768;
  const int i = x >> 7;
  return t[i] + (((t[i + 1] - t[i]) * (x & 127) + 64) >> 7);
}
static uint32_t root(uint64_t v) {                // largest whole number whose square is not above v
  uint64_t r = 0, b = 1ull << 62;
  while (b > v) b >>= 2;
  for (; b; b >>= 2) { if (v >= r + b) { v -= r + b; r = (r >> 1) + b; } else r >>= 1; }
  return (uint32_t)r;
}
static void ivec(const IVec &v, const int8_t *z, int32_t *y) {
  int32_t acc[16] __attribute__((aligned(16)));
  for (int r = 0; r < v.R; r += 16) {
    E2_BCAST(z, v.W + (size_t)r * v.C, (uint32_t)v.C >> 4, acc);
    for (int l = 0; l < 16; ++l) y[r + l] = (int32_t)(((int64_t)acc[l] * v.m[r + l] + (1 << 19)) >> 20) + v.b[r + l];
  }
  e2Macs += (double)v.R * v.C;
}
static void oddsNew(Odds &g) {                    // a radio packet begins: nothing is known yet
  memset(g.mem, 0, sizeof g.mem); memcpy(g.z, O.start, (size_t)O.h);
}
static void oddsPacket(Odds &g) {                 // a codec packet begins
  const int h = O.h;
  int8_t z[HMAX + 48] __attribute__((aligned(16)));
  memcpy(z, g.z, (size_t)h); ivec(O.wi, z, g.y);
  for (int i = 0; i < h; ++i) z[i] = (int8_t)((g.mem[i] * 127 + (1 << 14)) >> 15);
  ivec(O.wh, z, g.w);
  const int32_t *a = g.y, *b = g.w;
  for (int i = 0; i < h; ++i) {
    const int32_t r = look(O.sig, a[i] + b[i]), u = look(O.sig, a[h + i] + b[h + i]);
    const int32_t n = look(O.tanh, a[2 * h + i] + (int32_t)(((int64_t)r * b[2 * h + i] + (1 << 14)) >> 15));
    g.mem[i] = (u * g.mem[i] + (32768 - u) * n + (1 << 14)) >> 15;
    g.s[i] = g.mem[i] * 32;
  }
  memset(g.x, 0, sizeof g.x); g.k = 0;
}
static void oddsCounts(Odds &g) {                 // -> g.c, none of them 0
  const int h = O.h, k = g.k;
  int8_t z[HMAX + 48] __attribute__((aligned(16)));
  int32_t m = 0; int64_t q = 0;
  for (int i = 0; i < h; ++i) { const int32_t a = (g.s[i] + 16) >> 5; m += a; q += (int64_t)a * a; }
  const uint32_t N = root((uint64_t)(h * q - (int64_t)m * m + O.eps));
  const int32_t R = (int32_t)(((uint64_t)O.ka[k] << 18) / N);
  for (int i = 0; i < h; ++i) z[i] = q127((int32_t)(((int64_t)(h * ((g.s[i] + 16) >> 5) - m) * R + (1ll << 37)) >> 38));
  ivec(O.a[k], z, g.y);
  for (int i = 0; i < O.mid; ++i) {
    const int32_t x = g.y[i], y = x >= 32768 ? x : x < -32768 ? 0 : look(O.gelu, x);
    z[i] = q127((int32_t)(((int64_t)y * O.kb[k] + (1 << 19)) >> 20));
  }
  ivec(O.b[k], z, g.y);
  const int n = g.N = k ? 256 : (255 + O.step) / O.step;
  int32_t top = g.y[0]; int at = 0;
  for (int i = 1; i < n; ++i) if (g.y[i] > top) { top = g.y[i]; at = i; }               // the first of the likeliest
  uint32_t sum = 0;
  for (int i = 0; i < n; ++i) { const int32_t d = top - g.y[i]; sum += g.c[i] = d < 24 * 256 ? (uint32_t)O.two[d & 255] >> (d >> 8) : 0; }
  const uint32_t f = (uint32_t)(((uint64_t)(65536 - n) << 32) / sum);
  uint32_t rest = 65536;
  for (int i = 0; i < n; ++i) { g.c[i] = 1 + (uint32_t)(((uint64_t)g.c[i] * f) >> 32); rest -= g.c[i]; }
  g.c[at] += rest;
}
static void oddsTell(Odds &g, int s) {            // what that byte was
  const int h = O.h, k = g.k++;
  const int8_t *e = O.e + ((size_t)k * 256 + s) * h; const int32_t em = O.em[256 * k + s];
  for (int i = 0; i < h; ++i) g.x[i] += e[i] * em;
  if (g.k < O.n) {
    const int8_t *q = O.i + ((size_t)k * 256 + s) * h; const int32_t im = O.im[256 * k + s];
    for (int i = 0; i < h; ++i) g.s[i] += q[i] * im;
  } else
    for (int i = 0; i < h; ++i) g.z[i] = q127((g.x[i] + 32768) >> 16);
}

// ---------------------------------------------------------------- range coder
struct Coder {                                    // can be copied: its bytes in `out` behind `len` do not count yet
  uint8_t *out; int cap, len = -1, n = 1;         // the first byte that comes is always 0 and is left out
  uint64_t low = 0; uint32_t rng = 0xffffffffu; uint8_t hold = 0;
  Coder(uint8_t *o, int c) : out(o), cap(c) {}
  void emit(uint8_t b) { if (len >= 0 && len < cap) out[len] = b; ++len; }
  void shift() {
    if (low < 0xff000000u || low >> 32) {
      const uint8_t c = (uint8_t)(low >> 32);
      emit((uint8_t)(hold + c));
      for (; n > 1; --n) emit((uint8_t)(0xff + c));
      n = 0; hold = (uint8_t)(low >> 24);
    }
    ++n; low = (low & 0x00ffffffu) << 8;
  }
  void put(const uint32_t *c, int s) {
    const uint32_t r = rng >> 16; uint32_t before = 0;
    for (int i = 0; i < s; ++i) before += c[i];
    low += (uint64_t)r * before; rng = r * c[s];
    while (rng < 1u << 24) { rng <<= 8; shift(); }
  }
  int end() {                                     // the shortest ending that still falls into the last range -> bytes
    uint64_t v = low;
    for (int k = 24; k >= 0; k -= 8) { v = (low + (1u << k) - 1) >> k << k; if (v < low + rng) break; }
    low = v;
    for (int i = 0; i < 5; ++i) shift();
    int m = len; while (m > 0 && !out[m - 1]) --m;                                      // the reader adds zeros behind the end
    return m;
  }
};
struct Decoder {
  const uint8_t *b; int n, p = 0; uint32_t code = 0, rng = 0xffffffffu;
  Decoder(const uint8_t *d, int bytes) : b(d), n(bytes) { for (int i = 0; i < 4; ++i) next(); }
  void next() { code = code << 8 | (p < n ? b[p] : 0); ++p; }
  int get(const uint32_t *c) {
    const uint32_t r = rng >> 16; uint32_t v = code / r, before = 0; int s = 0;
    if (v > 65535) v = 65535;
    while (v >= before + c[s]) before += c[s++];  // they add up to 65536, so it ends in time
    code -= r * before; rng = r * c[s];
    while (rng < 1u << 24) { rng <<= 8; next(); }
    return s;
  }
};

static void unpackOne(Odds &g, Decoder &d, uint8_t *out) {                                // the next codec packet
  oddsPacket(g);
  for (int k = 0; k < O.n; ++k) {
    oddsCounts(g);
    const int s = d.get(g.c) * (k ? 1 : O.step);
    out[k] = (uint8_t)s; oddsTell(g, s);
  }
}
int e2Unpack(const uint8_t *packet, int bytes, uint8_t *out, int most, int *start, bool *last) {
  int count;
  if (!e2Header(packet, bytes, start, &count, last) || count > most) return 0;
  Odds *g = (Odds *)zalloc(sizeof(Odds));
  if (!g) { e2Log("! out of memory for a radio packet\n"); return 0; }
  const int h = headBytes(packet, bytes);
  Decoder d(packet + h, bytes - h);
  oddsNew(*g);
  for (int t = 0; t < count; ++t, out += O.n) unpackOne(*g, d, out);
  e2Free(g);
  return count;
}
