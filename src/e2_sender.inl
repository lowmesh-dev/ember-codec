// Ember voice codec. Copyright (c) 2026 LowMesh LLC.
// SPDX-License-Identifier: CC-BY-NC-4.0
// Ember sender: microphone sound -> packets while it is being recorded (part of e2_engine.cpp, see
// e2_engine.h). It works in steps of 16 packets (0.64 s) and needs to hear 1.02 s from the start of each; the window it
// keeps does not grow with the message.
//
//   filter     background noise out (e2_filter.inl)
//   front      rumble out, level, pauses quieter
//   pitch      tracker: how well the sound repeats after every lag
//              (the voice below 1 kHz, and its pulses), the best way through the lags. If the model file has it (pt.*), a
//              small network first takes out of these maps what noise in the room did to them
//   line       the pitch that is sent: one value per packet, the cheapest line that stays close to the voice
//   network    104 spectrum values and 3 of the pitch every 8 ms -> 8 numbers per word
//   choice     byte after byte: the word that is close and that the guesser expects (bits are what counts), straight into
//              the radio packet (e2_odds.inl)

const char *const e2SendName[E2S_CATS] = {"filter", "front", "pitch", "features", "network", "choice"};
int64_t e2SendUs[E2S_CATS];
int e2SentBytes, e2SentCuts;

struct STimer {
  int c; int64_t t0;
  explicit STimer(int k) : c(k), t0(e2Micros()) {}
  ~STimer() { e2SendUs[c] += e2Micros() - t0; }
};

INL float fln(float x) { return flog2(x) * 0.693147180559945f; }
INL float fexp2(float x) { return fexp(x * 0.693147180559945f); }
INL float clamp(float x, float a, float b) { return x < a ? a : x > b ? b : x; }

// ---------------------------------------------------------------- model
struct SendModel {
  bool ok = false;
  In8 preI, downI, outI; Prod pre, down, out; Blk b1[5], b2[3], end;
  const int8_t *zero = nullptr;                   // what a value of 0 is in the first layer's 8 bits
  const int32_t *mk = nullptr; const float *mw = nullptr;      // triangles of the two spectra: first bin, count; weights
  float price = 0, priceP = 0, near = 0;          // what a bit costs: words, pitch, pitch line
  float price0 = 0;                               // the model file's own price for the words
  float rate = 0, bucket = 0, base = 0;           // e2SendRate: bits/s aimed at; bits spent beyond it so far; the price it started from
  const float *unit = nullptr;                    // the usual error of each word
};
static SendModel D;
bool e2CanSend() { return e2CanPack() && D.ok; }
struct PtNet {                                    // the maps without the noise: a small network
  bool ok = false;
  Prod pre, fi, bi, out;                          // first layer; what the two cells get from it; last layer
  const int8_t *fh = nullptr, *bh = nullptr;      // what a cell gets from its own state: [18][96][16], 16 rows side by side
  const float *fhr = nullptr, *fhb = nullptr, *bhr = nullptr, *bhb = nullptr, *kx = nullptr;
  float g0 = 0, g1 = 0;                           // it is off below this much to clean in a message, fully on above
};
static PtNet PT;
static void loadPitchNet(File &f);
static void dropSender() { D = SendModel(); PT = PtNet(); }

static float gHannP[320], gHannE[200], gTw1k[2 * 257], gHann128w[128], gHB[12], gHB0, gLP[31], gUp[137], gCand[49];
static void lagTables();
static double bessel0(double x) { double s = 1, t = 1; for (int k = 1; k < 30; ++k) { t *= x * x / (4.0 * k * k); s += t; } return s; }
static double kaiser(int k, int n, double beta) { const double a = 2.0 * k / (n - 1) - 1; return bessel0(beta * sqrt(1 - a * a > 0 ? 1 - a * a : 0)) / bessel0(beta); }

static void loadSender(File f) {
  D = SendModel();
  if (!f.has("g.set")) return;
  SendModel &d = D;
  for (int i = 0; i < 5; ++i) { char s[8] = "s1.0"; s[3] = (char)('0' + i); rdBlk(f, s, d.b1[i]); }
  for (int i = 0; i < 3; ++i) { char s[8] = "s2.0"; s[3] = (char)('0' + i); rdBlk(f, s, d.b2[i]); }
  if (f.bad) return;
  const int C1 = d.b1[0].C, C2 = d.b2[0].C;
  int n;
  rdIn(f, "spre", d.preI, 107); rdProd(f, "spre.0", d.pre, C1, 107 * 5); d.zero = f.b("spre.zero", n);
  rdIn(f, "sdown", d.downI, C1); rdProd(f, "sdown.0", d.down, C2, C1 * 5);
  rdIn(f, "sout", d.outI, C2); rdProd(f, "sout.0", d.out, 8 * M.words, C2);
  d.end.C = C2; d.end.in = d.outI;
  d.mk = f.i("mel.k", 2 * 84); d.mw = f.f("mel.w");
  const float *q = f.f("g.set", 3);
  d.unit = f.f("g.unit", M.words);
  if (f.bad) return;
  d.price = d.price0 = q[0]; d.priceP = q[1]; d.near = q[2];
  for (int i = 0; i < 320; ++i) gHannP[i] = (float)(0.5 - 0.5 * cos(2 * M_PI * (i + 1) / 321));
  for (int i = 0; i < 200; ++i) gHannE[i] = (float)(0.5 - 0.5 * cos(2 * M_PI * (i + 1) / 201));
  for (int i = 0; i < 128; ++i) gHann128w[i] = (float)((0.5 - 0.5 * cos(2 * M_PI * i / 128)) / 64);
  for (int k = 0; k <= 256; ++k) { gTw1k[2 * k] = (float)cos(2 * M_PI * k / 1024); gTw1k[2 * k + 1] = (float)sin(2 * M_PI * k / 1024); }
  for (int i = 0; i < 137; ++i) gUp[i] = (float)(1.5 * log2((14.0 + i) / (13.0 + i)));
  for (int i = 0; i < 49; ++i) gCand[i] = (float)exp2((i - 24) * (0.0565835283663675 / 24));
  double hb[47], lp[61], s1 = 0, s2 = 0;
  for (int i = 0; i < 47; ++i) { const int k = i - 23; s1 += hb[i] = (k ? (k & 1 ? sin(M_PI * k / 2) / (M_PI * k / 2) : 0.0) : 1.0) * kaiser(i, 47, 5.0); }
  for (int i = 0; i < 61; ++i) { const double k = (i - 30) * 2 * 1050 / 8000.0; s2 += lp[i] = (i != 30 ? sin(M_PI * k) / (M_PI * k) : 1.0) * kaiser(i, 61, 4.5); }
  gHB0 = (float)(hb[23] / s1);
  for (int i = 0; i < 12; ++i) gHB[i] = (float)(hb[24 + 2 * i] / s1);                    // taps at +-1, 3, 5 ... 23
  for (int i = 0; i < 31; ++i) gLP[i] = (float)(lp[30 + i] / s2);
  lagTables();
  loadPitchNet(f);
  d.ok = !f.bad;
}

// ---------------------------------------------------------------- one recording
enum {
  PAST = 40, XW = PAST + S1 + 48, FW = XW + 8,    // window in slow frames: 40 that are done, the 80 of this step, 48 after them; 8 zeros
  NLAG = 138, LAG0 = 13, HH = 64,                 // lags of 13 .. 150 samples at 8 kHz, samples of a slow frame there
  ZP = 4 + S1 + 16, ZD = 3 + S1 + 13,             // windows in 8 bits of "pre" (4 old columns) and "down" (3)
  OPEN = 1 << 28,                                 // frames of a recording that has not ended
  BLOCKS = 8192, SENT = 256,                      // 10 ms blocks (82 s) and packets that are remembered, both going round
};
static const float kLo = 5.78135971352466f, kHi = 9.22881869049588f, kStep = 0.0135194469685146f;            // log2 of 55 and 600 Hz, 16 cents
static const float k180 = 7.49185309632967f;
struct Choice;
struct Fill { int t = 0; float y = 0; bool any = false; };       // the last frame with a pitch of its own
struct Talk {
  bool on = false, last = false, pitched = false; // under way; its end is known; the pitch is done up to it
  int s = 0, T = OPEN, P = OPEN / 5;              // step; slow frames and packets of the recording
  int most = 0, got = 0, sent = 0;                // packets there is room for, samples taken, packets done
  uint8_t *raw = nullptr;                         // wanted by tests: all packets as they were before the coder
  // front; blocks are 10 ms, counted from the start of the recording
  float y[4] = {0, 0, 0, 0}, sum = 0, g = 1, fl = 1e9f, cur = -1;
  int in = 0, nx = 0, seen = 0, judged = 0, fin = 0, hold = 0;
  float *pw = nullptr; uint8_t *open = nullptr;   // block f at f % BLOCKS: its power, whether the gate is open
  // window of the sound: 16 kHz; 8 kHz, that below 1 kHz, the pulses as bumps, those without their average
  float *x = nullptr, *full = nullptr, *low = nullptr, *o = nullptr, *od = nullptr;
  int nb = PAST, nl = PAST, nr = PAST, no = PAST, nd = PAST, na = PAST, nm = PAST;       // frames of the window that each has
  float lpc[11], res[7];
  bool lpcOn = false;
  float eLow = 0, eOd = 0, top = -200.0f;         // energy so far, loudest frame
  int16_t *A = nullptr, *Mm = nullptr;            // [frame][NLAG], 16384 = repeats exactly
  // with the network for the maps: the pulses' map in 8 bits, the tracker's own map, work space, the forward cell's state
  int16_t *M0 = nullptr; int8_t *b8 = nullptr, *px = nullptr, *po = nullptr; float *pg = nullptr, ph[96];
  float pcs = 0, pcw = 0, ptop = -200.0f;         // how much there was to clean so far, in how many frames; loudest frame it saw
  int pn = PAST, pk = 0;                          // frames it has seen
  float *cm = nullptr; int cj = 0;                // balance bytes: frame j's bands at j % CRING; frames done
  uint8_t *back = nullptr, *p = nullptr, *q = nullptr, *was = nullptr, *flag = nullptr, *on1 = nullptr;
  float *e = nullptr, *w = nullptr, *va = nullptr, *f1 = nullptr, *rate = nullptr, *much = nullptr;
  float *f0 = nullptr, *v = nullptr, *line = nullptr, *vm = nullptr;                    // log2 Hz, voicing, log2 Hz, voicing
  float v1[NLAG], v2[NLAG], s0 = 0, s1 = -0.2f;   // where the searches stand at the start of the step
  int hist[NLAG], heard = 0;
  Fill l1, l2;
  uint8_t *byte = nullptr, *voiced = nullptr;     // packet p at p % SENT: the pitch as sent, whether there is a voice
  int fixed = 0;
  // network
  int8_t *z = nullptr, *zd = nullptr;
  float *w0 = nullptr, *w1 = nullptr, *h1 = nullptr, *h2 = nullptr;
  Choice *ch = nullptr;
  int chunk = 0;                                  // of clean sound, for tests
  void *mem[56]; int nmem = 0;
};
static Talk K;
constexpr float E2_LEVEL = 0.0025f;               // mean power of a usual recording
INL int base() { return S1 * K.s - PAST; }        // slow frame at the start of the window

// ---------------------------------------------------------------- front: rumble, level, gate
static void take(const float *in, int n) {        // into the window, without what is below 100 Hz (second order)
  const float k = 0.0196374778f, nr = 1.0f / (1.0f + 1.41421356f * k + k * k);
  const float a1 = 2.0f * (k * k - 1.0f) * nr, a2 = (1.0f - 1.41421356f * k + k * k) * nr;
  float x1 = K.y[0], x2 = K.y[1], y1 = K.y[2], y2 = K.y[3], s = K.sum;
  for (int i = 0; i < n; ++i) {
    const float v = in[i];
    const float y = fma3(v - 2.0f * x1 + x2, nr, -(a1 * y1 + a2 * y2));
    x2 = x1; x1 = v; y2 = y1; y1 = y; K.x[K.nx++] = y; s = fma3(y, y, s);
    if (++K.in == 160) { K.pw[K.seen++ & (BLOCKS - 1)] = s * 0.00625f; s = 0; K.in = 0; }
  }
  K.y[0] = x1; K.y[1] = x2; K.y[2] = y1; K.y[3] = y2; K.sum = s;
}
// Level and gate for what can be decided: the gate opens 150 ms before the sound that opens it. The level is the one of
// the blocks within 30 dB of the loudest so far; with little speech so far a usual level counts as well.
static void sendFront() {
  const int b0 = 64 * K.s - 32, end = K.last ? 4 * K.P : K.seen, fe = K.last ? end : end - 15;
  if (fe <= K.fin) return;
  float L = 0, s = 0; int c = 0;
  const int old = imax(0, end - BLOCKS);
  auto power = [](int f) { return K.pw[f & (BLOCKS - 1)]; };
  auto open = [](int f) -> uint8_t & { return K.open[f & (BLOCKS - 1)]; };
  for (int f = old; f < end; ++f) L = power(f) > L ? power(f) : L;
  const bool early = end < 250;
  float least = L * 0.00099856f;
  if (early && least < 0.05f * E2_LEVEL) least = 0.05f * E2_LEVEL;
  for (int f = old; f < end; ++f) if (power(f) >= least) { s += power(f); ++c; }
  const float w = early && c < 40 ? (float)(40 - c) : 0.0f, mean = (s + w * E2_LEVEL) / ((float)c + w);
  const float g = L < 4e-6f && !early ? 1.0f : clamp(0.1f / fsq(mean), 0.25f, 8.0f);
  for (int f = K.judged; f < end; ++f) {
    const float r = fsq(power(f)) * g;
    K.fl = r < K.fl * 1.007f ? r : K.fl * 1.007f;
    const float lim = K.fl * 3.16f > 0.004f ? K.fl * 3.16f : 0.004f;
    if (r > 0.03f || r > lim) K.hold = 16;
    open(f) = K.hold > 0; K.hold -= K.hold > 0;
  }
  K.judged = imax(K.judged, end);
  const float pa = fexp(-1.0f / 160.0f), pr = fexp(-1.0f / 1280.0f), g0 = K.fin ? K.g : g, dg = (g - g0) / (float)(160 * (fe - K.fin));
  int next = K.fin - 1;                           // the first open block from here on
  for (int f = K.fin, i = 0; f < fe; ++f) {
    if (next < f) { next = f; while (next < end && !open(next)) ++next; }
    const bool op = next <= f + 15 && next < end;
    const float tg = op ? 1.0f : 0.1f;
    if (K.cur < 0) K.cur = tg;
    float *x = K.x + 160 * (f - b0), d = K.cur - tg;
    const float p = d < 0 ? pa : pr;
    if (d < 1e-5f && d > -1e-5f) d = 0;
    for (int j = 0; j < 160; ++j, ++i) {
      float v = x[j] * fma3((float)i, dg, g0); const float a = v < 0 ? -v : v;
      if (a > 0.7f) { const float y = 0.7f + 0.28f * ftanh((a - 0.7f) * 3.5714286f); v = v < 0 ? -y : y; }
      d *= p; x[j] = v * (tg + d);
    }
    K.cur = tg + d;
  }
  if (e2Tap) e2Tap("front", K.s, K.x + 160 * (K.fin - b0), 160 * (fe - K.fin));
  K.g = g; K.fin = fe;
}

// ---------------------------------------------------------------- balance bytes: the level meter (e2_colour.inl)
enum { CRING = 2048 };                            // frames (8 ms) that are remembered: more than the longest radio packet has
// the frames whose sound is final by now. Frame j: the 512 samples in front of sample 128 j; those after the recording's end count as silence
static void meterFrames() {
  const int b0 = base(), upto = K.last ? K.T + 4 : 160 * K.fin / 128;
  float *x = gScratch[1], *y = x + 1024, spare[CFR];
  for (; K.cj <= upto; K.cj += 2) {
    const bool two = K.cj + 1 <= upto;
    if (!two && !K.last) break;
    const float *s = K.x + 128 * (K.cj - 4 - b0);
    twoFrames(s, s + 128, x, y);
    twoLevels(y, K.cm + (size_t)(K.cj & (CRING - 1)) * CFR, two ? K.cm + (size_t)((K.cj + 1) & (CRING - 1)) * CFR : spare);
    if (e2Tap) for (int q = 0; q <= (int)two; ++q) e2Tap("cband", K.cj + q, K.cm + (size_t)((K.cj + q) & (CRING - 1)) * CFR, CFR);
  }
}

// ---------------------------------------------------------------- spectra of real signals
// y: transform of 512 points of r[2n] + i r[2n+1] (r: 1024 real values) -> size of bins 0..512
INL void split1k(const float *y, float *mag) {
  for (int k = 0; k <= 256; ++k) {
    const int c = (512 - k) & 511, q = k & 511;
    const float zr = y[2 * q], zi = y[2 * q + 1], wr = y[2 * c], wi = -y[2 * c + 1];
    const float er = zr + wr, ei = zi + wi, or_ = zi - wi, oi = wr - zr;                  // even, odd (times 2)
    const float cs = gTw1k[2 * k], sn = gTw1k[2 * k + 1];
    const float tr = fma3(or_, cs, oi * sn), ti = fma3(oi, cs, -(or_ * sn));
    const float ar = er + tr, ai = ei + ti, br = er - tr, bi = ei - ti;
    mag[k] = 0.5f * fsq(fma3(ar, ar, ai * ai)); mag[512 - k] = 0.5f * fsq(fma3(br, br, bi * bi));
  }
}

// ---------------------------------------------------------------- pitch
// frames a .. b - 1 of the window; 16 kHz -> 8 kHz
static void halve(int a, int b) {
  float q[HH * 2 + 48];
  for (int t = a; t < b; ++t) {
    memcpy(q, K.x + 128 * t - 23, sizeof(float) * (128 + 46));
    for (int i = 0; i < HH; ++i) {
      const float *c = q + 23 + 2 * i;
      float s = c[0] * gHB0;
      for (int k = 0; k < 12; k += 2) { s = fma3(c[2 * k + 1] + c[-2 * k - 1], gHB[k], s); s = fma3(c[2 * k + 3] + c[-2 * k - 3], gHB[k + 1], s); }
      K.full[HH * t + i] = s;
    }
  }
}
static void lowpass(int a, int b) {               // below 1 kHz
  float q[HH + 64];
  for (int t = a; t < b; ++t) {
    memcpy(q, K.full + HH * t - 32, sizeof q);
    for (int i = 0; i < HH; ++i) {
      const float *c = q + 32 + i;
      float s = c[0] * gLP[0];
      for (int k = 1; k < 31; k += 3) { s = fma3(c[k] + c[-k], gLP[k], s); s = fma3(c[k + 1] + c[-k - 1], gLP[k + 1], s); s = fma3(c[k + 2] + c[-k - 2], gLP[k + 2], s); }
      K.low[HH * t + i] = s; K.eLow = fma3(s, s, K.eLow);
    }
  }
}
// the pulses of the voice as bumps: what a prediction from the last 10 samples does not explain, made positive and smooth
static void predictor(int t, float *a) {          // fitted to 25 ms around the start of a frame
  enum { O = 10 };
  float f[200 + O], R[O + 1];
  const float *s = K.full + HH * t - 100;
  for (int i = 0; i < 200; ++i) f[i] = s[i] * gHannE[i];
  memset(f + 200, 0, sizeof(float) * O);
  for (int k = 0; k <= O; ++k) {
    float s0 = 0, s1 = 0;
    for (int i = 0; i < 200; i += 2) { s0 = fma3(f[i], f[i + k], s0); s1 = fma3(f[i + 1], f[i + 1 + k], s1); }
    R[k] = s0 + s1;
  }
  R[0] = R[0] * 1.0005f + 1e-9f;
  float e = R[0];
  memset(a, 0, sizeof(float) * (O + 1)); a[0] = 1;
  for (int i = 1; i <= O; ++i) {
    float s1 = 0, b[O + 1];
    for (int j = 0; j < i; ++j) s1 = fma3(a[j], R[i - j], s1);
    const float k = -s1 / e;
    for (int j = 1; j <= i; ++j) b[j] = fma3(k, a[i - j], a[j]);
    memcpy(a + 1, b + 1, sizeof(float) * i);
    e *= 1.0f - k * k;
  }
}
static void bumps(int a, int b) {                 // -> K.o up to 3 samples before frame b, at the end of the recording all
  enum { O = 10 };
  static const float h[4] = {0.02599506f, 0.09181687f, 0.16666667f, 0.2155214f};         // one half of 8 values
  if (a < b && !K.lpcOn) { predictor(a, K.lpc); memset(K.res, 0, sizeof K.res); K.lpcOn = true; }
  float q[7 + HH], a1[O + 1], d[O + 1];
  auto smooth = [&](float *o, int n) { for (int j = 0; j < n; ++j) o[j] = h[0] * (q[j] + q[j + 7]) + h[1] * (q[j + 1] + q[j + 6]) + h[2] * (q[j + 2] + q[j + 5]) + h[3] * (q[j + 3] + q[j + 4]); };
  for (int t = a; t < b; ++t) {
    predictor(t + 1, a1);
    for (int k = 0; k <= O; ++k) d[k] = (a1[k] - K.lpc[k]) * (1.0f / HH);
    const float *s = K.full + HH * t;
    memcpy(q, K.res, sizeof K.res);
    for (int i = 0; i < HH; ++i) {
      float v0 = 0, v1 = 0;
      for (int k = 0; k <= O; ++k) { v0 = fma3(K.lpc[k], s[i - k], v0); v1 = fma3(d[k], s[i - k], v1); }
      v0 = fma3((float)i, v1, v0);
      q[7 + i] = v0 < 0 ? -v0 : v0;
    }
    smooth(K.o + HH * t - 3, HH);
    memcpy(K.res, q + HH, sizeof K.res); memcpy(K.lpc, a1, sizeof a1);
  }
  if (K.last && b > PAST) { memcpy(q, K.res, sizeof K.res); memset(q + 7, 0, sizeof(float) * 3); smooth(K.o + HH * b - 3, 3); }
}
static void centred(int a, int b) {               // without their average over 20 ms
  for (int t = a; t < b; ++t) {
    const float *o = K.o + HH * t;
    float s = 0;
    for (int j = -80; j < 80; ++j) s += o[j];
    for (int i = 0; i < HH; ++i) { s += o[i + 80]; const float v = fma3(s, -1.0f / 161.0f, o[i]); K.od[HH * t + i] = v; K.eOd = fma3(v, v, K.eOd); s -= o[i - 80]; }
  }
}
// x: 8 kHz; R[t][lag]: how well the stretch of `hops` * 8 ms around the middle of frame t repeats after each lag
struct RepJob { const float *x; int from, to, hops; float tiny; int16_t *R; float *level; };
static void repJob(void *arg, int la, int lb) {   // lags la .. lb - 1
  const RepJob &j = *(const RepJob *)arg;
  const int W = j.hops * HH;
  float *ring = gScratch[la ? 1 : 0], *q = ring + 4 * NLAG, *iv = q + HH + 152;
  for (int b = j.from; b < j.to + j.hops - 1; ++b) {
    memcpy(q, j.x + HH / 2 - W / 2 + HH * b - 75, sizeof(float) * (HH + 152));
    const float *s = q + 75;
    float *h = ring + (b % j.hops) * NLAG;
    for (int l = la; l < lb; ++l) {
      const int L = LAG0 + l;
      const float *u = s - L / 2, *v = s + (L + 1) / 2;
      float p = 0, r = 0;
      for (int i = 0; i < HH; i += 8) {
        const float u0 = u[i], u1 = u[i + 2], u2 = u[i + 4], u3 = u[i + 6], v0 = v[i], v1 = v[i + 2], v2 = v[i + 4], v3 = v[i + 6];
        p = fma3(u0, v0, p); r = fma3(u1, v1, r); p = fma3(u2, v2, p); r = fma3(u3, v3, r);
      }
      h[l] = p + r;
    }
    const int t = b - j.hops + 1;
    if (t < j.from) continue;
    const float *c = j.x + HH * t + HH / 2 - 75 - W / 2;                                 // window around c + d, d = -75 .. 75
    float e = 0;
    for (int i = 0; i < W; ++i) e = fma3(c[i], c[i], e);
    for (int d = 0; d <= 150; ++d) {
      if (d == 75 && !la && j.level) j.level[t] = e;
      iv[d] = 1.0f / fsq((e > 0 ? e : 0.0f) + j.tiny);
      e = fma3(c[d + W], c[d + W], e); e = fma3(-c[d], c[d], e);
    }
    int16_t *o = j.R + (size_t)t * NLAG;
    for (int l = la; l < lb; ++l) {
      const int L = LAG0 + l;
      float C = ring[l];
      for (int k = 1; k < j.hops; ++k) C += ring[k * NLAG + l];
      o[l] = (int16_t)rne(clamp(2.0f * C * iv[75 - L / 2] * iv[75 + (L + 1) / 2], -1.9f, 1.9f) * 16384.0f);
    }
  }
}
static void repeats(const float *x, int a, int b, int hops, float rel, float energy, int frames, int16_t *R, float *level) {
  if (b <= a) return;
  RepJob j{x, a, b, hops, (float)(hops * HH) * (1e-7f + rel * energy / (float)(frames * HH)), R, level};
  split2(repJob, &j, NLAG / 2, NLAG);
}
static float gShort[NLAG], gLagL[NLAG], gFar[NLAG];
static void lagTables() { for (int i = 0; i < NLAG; ++i) { gLagL[i] = flog2((float)(LAG0 + i)); gShort[i] = 0.04f * (gLagL[i] - gLagL[0]); } }
// the way through the lags with the highest sum; changes of pitch cost. What a change costs grows along the lags, so two
// sweeps find the best way to every lag. at: where the search stood before frame PAST, moved on by one step
static void path(int end, const float *far, float *at, uint8_t *p) {
  float b[NLAG]; uint8_t k[NLAG];
  memcpy(b, at, sizeof b);
  for (int t = PAST; t < end; ++t) {
    if (t == PAST + S1) { float m = b[0]; for (int i = 1; i < NLAG; ++i) m = b[i] > m ? b[i] : m; for (int i = 0; i < NLAG; ++i) at[i] = b[i] - m; }
    for (int i = 0; i < NLAG; ++i) k[i] = (uint8_t)i;
    float l = b[0]; uint8_t kl = 0;
    for (int i = 1; i < NLAG; ++i) { l -= gUp[i - 1]; if (l > b[i]) { b[i] = l; k[i] = kl; } else { l = b[i]; kl = (uint8_t)i; } }
    l = b[NLAG - 1]; kl = k[NLAG - 1];
    for (int i = NLAG - 2; i >= 0; --i) { l -= gUp[i]; if (l > b[i]) { b[i] = l; k[i] = kl; } else { l = b[i]; kl = k[i]; } }
    memcpy(K.back + (size_t)(t - PAST) * NLAG, k, NLAG);
    const float w = K.w[t];
    if (w > 0) {
      const int16_t *m = K.Mm + (size_t)t * NLAG;
      for (int i = 0; i < NLAG; ++i) b[i] = fma3(w, (float)m[i] * 6.103515625e-5f - far[i], b[i]);
    }
  }
  int i = 0;
  for (int j = 1; j < NLAG; ++j) if (b[j] > b[i]) i = j;
  for (int t = end - 1; t >= PAST; --t) { p[t] = (uint8_t)i; i = K.back[(size_t)(t - PAST) * NLAG + i]; }
}
// whole lags -> log2 Hz, to a few cents: the pitch within 4 % whose overtones up to 3.8 kHz carry the most
static float between(int t) {                     // from the lag and its two neighbours
  const int i = imin(imax(K.p[t], 1), NLAG - 2);
  const int16_t *a = K.A + (size_t)t * NLAG + i;
  const float y0 = a[-1], y1 = a[0], y2 = a[1];
  return 8000.0f / ((float)(LAG0 + i) + clamp(0.5f * (y0 - y2) / (y0 - 2 * y1 + y2 - 1.6e-5f), -1.0f, 1.0f));
}
static void fineJob(void *arg, int a, int b) {    // frames arg[a] .. arg[b - 1]
  const uint8_t *todo = (const uint8_t *)arg;
  float *x = gScratch[a ? 1 : 0], *y = x + 1024, *m = y + 1024;                          // 513 values
  for (int n = a; n < b; ++n) {
    const int t = todo[n];
    float f = between(t), sum[49];
    const float *s = K.full + HH * t + HH / 2 - 160;
    for (int k = 0; k < 320; ++k) x[k] = s[k] * gHannP[k];
    memset(x + 320, 0, sizeof(float) * 192);
    cfft512<false, true>(x, y);
    split1k(y, m);
    for (int k = 0; k < 513; ++k) m[k] = fsq(m[k]);
    memset(sum, 0, sizeof sum);
    for (int h = 1; h <= 24 && f * (float)h * 1.04f < 3800.0f; ++h) {
      const float g = f * (float)h * 0.128f;
      for (int c = 0; c < 49; ++c) {
        const float q = g * gCand[c]; const int j = (int)q; const float r = q - (float)j;
        const float m0 = m[j]; sum[c] = fma3(r, m[j + 1] - m0, sum[c] + m0);
      }
    }
    int c = 0;
    for (int k = 1; k < 49; ++k) if (sum[k] > sum[c]) c = k;
    c = imin(imax(c, 1), 47);
    const float d = clamp(0.5f * (sum[c - 1] - sum[c + 1]) / (sum[c - 1] - 2 * sum[c] + sum[c + 1] - 1e-9f), -1.0f, 1.0f);
    K.f1[t] = clamp(flog2(f * fexp2(((float)(c - 24) + d) * (0.0565835284f / 24.0f))), kLo, kHi);
  }
}
static void fine(int end) {
  static uint8_t todo[FW];
  int n = 0;
  for (int t = PAST; t < end; ++t) {
    const bool big = K.va[t] > 0.5f && K.w[t] > 0;
    if (big && K.was[t] == K.p[t]) continue;      // done in the step before
    K.was[t] = big ? K.p[t] : 255;
    if (big) todo[n++] = (uint8_t)t; else K.f1[t] = clamp(flog2(between(t)), kLo, kHi);
  }
  if (n) split2(fineJob, todo, n / 2, n);
}
// straight lines through everything that has no pitch of its own (K.flag), then a light smoothing
static void filled(int end, Fill &at, float *out) {
  const float *l = K.f1;
  const int first = imax(0, -base());             // of the recording
  Fill now = at;
  float before = 0;                               // the line at frame PAST - 1
  auto upTo = [&](int t, float y) {               // from the last one to this one
    const float d = now.any ? (y - now.y) / (float)(t - now.t) : 0.0f;
    for (int i = now.any ? imax(now.t + 1, PAST - 1) : PAST - 1; i <= t; ++i) { const float v = now.any ? fma3((float)(i - now.t), d, now.y) : y; if (i < PAST) before = v; else out[i] = v; }
  };
  if (now.any && now.t >= PAST - 1) before = now.y;
  for (int t = PAST; t < end; ++t) {
    if (!K.flag[t]) continue;
    const float a = l[imax(t - 1, first)], b = l[t], c = l[imin(t + 1, end - 1)];
    const float lo = a < b ? a : b, hi = a < b ? b : a, y = c < lo ? lo : c > hi ? hi : c;       // the middle one of three
    upTo(t, y); now.t = t; now.y = y; now.any = true;
    if (t < PAST + S1) at = now;
  }
  if (!now.any) { memcpy(out + PAST, l + PAST, sizeof(float) * (end - PAST)); return; }
  if (now.t < end - 1) upTo(end - 1, now.y);
  float p = first == PAST ? out[PAST] : before;
  for (int t = PAST; t < end; ++t) { const float c = out[t], nx = out[imin(t + 1, end - 1)]; out[t] = 0.2f * p + 0.6f * c + 0.2f * nx; p = c; }
}
// the bumps one by one -> pulses per second at every frame, and how much of the 40 ms around it is pulses
static void single(int end) {
  enum { R = 160 };
  static int16_t k[FW * HH / 13 + 8];
  static float all[FW], in[FW], cnt[FW];
  const float *o = K.o;
  const int first = imax(0, -base()), f0 = imax(PAST - 5, first), n0 = HH * first, n = HH * K.no;        // samples there are
  int nk = 0; float s = 0;
  for (int i = HH * f0; i < n; ++i) {             // the highest within 1.6 ms
    const int a = imax(i - R, n0), b = imin(i + R, n);
    if (!(i & 63)) { s = 0; for (int j = a; j < b; ++j) s += o[j]; }
    else { s += i + R <= n ? o[i + R - 1] : 0.0f; s -= i - R > n0 ? o[i - R - 1] : 0.0f; }
    const float v = o[i];
    if (v <= 1e-5f || (i > n0 && o[i - 1] > v) || (i + 1 < n && o[i + 1] > v) || v * (float)(b - a) <= 2.1f * s) continue;
    bool top = true;
    for (int j = imax(i - 13, n0); j <= imin(i + 13, n - 1) && top; ++j) top = o[j] <= v;
    if (!top) continue;
    float far = 0;
    for (int j = imax(i - 113, n0); j <= imin(i + 113, n - 1); ++j) far = o[j] > far ? o[j] : far;
    if (v > 0.3f * far && nk < (int)(sizeof k / sizeof *k)) k[nk++] = (int16_t)i;
  }
  for (int t = PAST; t < end; ++t) { K.rate[t] = 50.0f; K.much[t] = 0; }
  if (nk < 3) return;
  const int fa = imax(PAST - 2, first), fb = imin(end + 2, K.no);
  for (int t = fa, q = 0; t < fb; ++t) {
    float e = 0, p = 0; int c = 0;
    for (int i = HH * t; i < HH * t + HH; ++i) {
      while (q < nk && k[q] + 6 < i) ++q;
      const float ee = o[i] * o[i];
      e += ee;
      if (q < nk && k[q] - 6 <= i) { p += ee; ++c; }
    }
    all[t] = e; in[t] = p; cnt[t] = (float)c;
  }
  int hi = 0, lo2 = 0, hi2 = 0;
  for (int t = PAST; t < end; ++t) {
    const int c = HH * t + HH / 2;                // 40 ms around it: this frame and two on each side
    float e = 0, p = 0, m = 0; int f = 0;
    for (int j = imax(t - 2, fa); j <= imin(t + 2, fb - 1); ++j, ++f) { e += all[j]; p += in[j]; m += cnt[j]; }
    const float share = p / (e + 1e-12f), time = m / (float)(HH * f);
    while (hi < nk && k[hi] <= c) ++hi;           // first pulse after c
    while (lo2 < nk && k[lo2] < c - 200) ++lo2;
    while (hi2 < nk && k[hi2] < c + 200) ++hi2;
    const int j = imin(imax(hi, 1), nk - 1), gap = k[j] - k[j - 1];
    K.rate[t] = 8000.0f / (float)gap;
    if (c >= k[j - 1] - 40 && c <= k[j] + 40 && gap <= 170 && hi2 - lo2 >= 3) K.much[t] = clamp((share - time) / (1.0f - time), 0.0f, 1.0f);
  }
}
// everything of the window that has its repeats -> K.f0, v, line, vm
static void decide() {
  const int end = K.nm, keep = imin(PAST + S1, end);
  path(end, gShort, K.v1, K.p);
  // far below the speaker's usual pitch it is mostly two periods taken for one: once more
  int h[NLAG], n = K.heard;
  memcpy(h, K.hist, sizeof h);
  for (int t = PAST; t < end; ++t) {
    if (t == keep) { memcpy(K.hist, h, sizeof h); K.heard = n; }
    if (K.Mm[(size_t)t * NLAG + K.p[t]] > 11468 && K.w[t] > 0.3f) { ++h[K.p[t]]; ++n; }
  }
  if (n > 40) {
    int m = 0, s = h[0];
    while (s <= n / 2) s += h[++m];
    for (int i = 0; i < NLAG; ++i) { const float d = gLagL[i] - gLagL[m] - 0.35f; gFar[i] = gShort[i] + 0.3f * (d > 0 ? d : 0.0f); }
    path(end, gFar, K.v2, K.q);
    for (int t = PAST; t < end; ++t) {
      const float d = gLagL[K.p[t]] - gLagL[K.q[t]], a = d < 0 ? -d : d, b = d - 1.0f;
      if (a < 0.3f || (b < 0.25f && b > -0.25f)) K.p[t] = K.q[t];
    }
  } else memcpy(K.v2, K.v1, sizeof K.v2);
  for (int t = PAST; t < end; ++t) K.va[t] = clamp((float)K.Mm[(size_t)t * NLAG + K.p[t]] * 6.103515625e-5f, 0.0f, 1.0f);
  fine(end);
  for (int t = PAST; t < end; ++t) K.flag[t] = K.va[t] > 0.6f && K.w[t] > 0.1f;
  filled(end, K.l1, K.line);
  single(end);
  // single pulses, clearly slower than the voice, and no even voice below them: one or the other, changing costs
  float s0 = K.s0, s1 = K.s1;
  for (int t = PAST; t < end; ++t) {
    if (t == PAST + S1) { const float m = s0 > s1 ? s0 : s1; K.s0 = s0 - m; K.s1 = s1 - m; }
    const int16_t *m = K.Mm + (size_t)t * NLAG; const int p = K.p[t];
    const int near = imax(m[p], imax(m[imax(p - 1, 0)], m[imin(p + 1, NLAG - 1)]));
    float g = -1.0f;
    if (flog2(K.rate[t]) < K.line[t] - 0.432959407f && K.A[(size_t)t * NLAG + p] < 14418) g = K.w[t] * (1.2f * K.much[t] - (float)near * 6.103515625e-5f);
    K.flag[t] = (uint8_t)((s1 - 0.2f > s0 ? 1 : 0) | (s0 - 0.2f > s1 ? 2 : 0));
    const float n0 = s0 > s1 - 0.2f ? s0 : s1 - 0.2f, n1 = (s1 > s0 - 0.2f ? s1 : s0 - 0.2f) + g;
    s0 = n0; s1 = n1;
  }
  bool k = s1 - 0.2f > s0;
  for (int t = end - 1; t >= PAST; --t) { K.on1[t] = k; k = k ? !(K.flag[t] & 2) : (K.flag[t] & 1) != 0; }
  for (int t = PAST; t < end; ++t) K.flag[t] = !K.on1[t] && K.va[t] > 0.6f && K.w[t] > 0.1f;
  filled(end, K.l2, K.line);
  for (int t = PAST; t < end; ++t) {
    K.f0[t] = K.on1[t] ? clamp(flog2(K.rate[t]), kLo, kHi) : K.line[t];
    K.v[t] = (K.on1[t] ? K.much[t] : K.va[t]) * K.w[t];
    K.vm[t] = clamp(((K.on1[t] ? 0.0f : K.va[t]) * K.w[t] - 0.15f) * 2.0f, 0.0f, 1.0f);
  }
}

// ---------------------------------------------------------------- the maps without the noise
// Frames a .. z - 1 of the window; the first n of them get their final answer, the others one for now (the next step
// sees more behind them). In: K.A, K.b8, K.M0, K.e, and K.w as the tracker alone has it. Out: K.Mm, K.w.
enum { PG = 96, PX = 128, PIN = 2 * NLAG + 1, PLA = 19, PMOST = 112 };
static void loadPitchNet(File &f) {
  PT = PtNet();
  if (!f.has("pt.set")) return;
  PtNet p; int n;
  rdProd(f, "pt.pre", p.pre, PX, PIN); rdProd(f, "pt.fi", p.fi, 3 * PG, PX); rdProd(f, "pt.bi", p.bi, 3 * PG, PX); rdProd(f, "pt.out", p.out, NLAG + 1, 2 * PG);
  p.fh = f.b("pt.fh.T", n); f.size("pt.fh.T", n, 3 * PG * PG + 48); p.fhr = f.f("pt.fh.r", 3 * PG); p.fhb = f.f("pt.fh.b", 3 * PG);
  p.bh = f.b("pt.bh.T", n); f.size("pt.bh.T", n, 3 * PG * PG + 48); p.bhr = f.f("pt.bh.r", 3 * PG); p.bhb = f.f("pt.bh.b", 3 * PG);
  p.kx = f.f("pt.kx", PX);
  const float *g = f.f("pt.set", 2);
  if (f.bad) return;
  p.g0 = g[0]; p.g1 = g[1]; p.ok = true; PT = p;
}
INL int8_t qmap(int v) { return (int8_t)rne(clamp((float)v * (127.0f / 16384.0f), -127.0f, 127.0f)); }
// one step of a cell: gi from the first layer's output, the rest from its own state h
static void cellStep(const int8_t *T, const float *r, const float *b, const float *gi, float *h) {
  int8_t h8[PG] __attribute__((aligned(16))); int32_t acc[16] __attribute__((aligned(16))); float gh[3 * PG];
  for (int j = 0; j < PG; ++j) h8[j] = (int8_t)rne(h[j] * 127.0f);
  for (int g = 0; g < 3 * PG / 16; ++g) {
    E2_BCAST(h8, T + (size_t)g * PG * 16, PG >> 4, acc);
    for (int l = 0; l < 16; ++l) gh[16 * g + l] = fma3((float)acc[l], r[16 * g + l], b[16 * g + l]);
  }
  e2Macs += 3.0 * PG * PG;
  for (int j = 0; j < PG; ++j) {
    const float rr = sigm(gi[j] + gh[j]), zz = sigm(gi[PG + j] + gh[PG + j]), nn = ftanh(fma3(rr, gh[2 * PG + j], gi[2 * PG + j]));
    h[j] = fma3(zz, h[j] - nn, nn);
  }
}
static void cleanMaps(int a, int n, int z) {
  const int F = z - a, nt = (F + 15) >> 4;
  float er[PMOST], ws[PMOST], w0[PMOST], wn[PMOST], ch[PMOST];
  for (; K.pn < z; ++K.pn) K.ptop = K.e[K.pn] > K.ptop ? K.e[K.pn] : K.ptop;
  for (int t = 0; t < F; ++t) { er[t] = clamp(K.e[a + t] - K.ptop, -80.0f, 0.0f); ws[t] = clamp((er[t] + 42.0f) * (1.0f / 18.0f), 0.0f, 1.0f); w0[t] = K.w[a + t]; wn[t] = ws[t]; ch[t] = 0; }
  // first layer: the two maps and the level of 16 frames at a time -> PX values in 8 bits
  for (int k = 0; k < nt; ++k) {
    int8_t *d = gArena;
    for (int i = 0; i < NLAG; ++i, d += 16) for (int l = 0; l < 16; ++l) d[l] = 16 * k + l < F ? qmap(K.A[(size_t)(a + 16 * k + l) * NLAG + i]) : 0;
    for (int i = 0; i < NLAG; ++i, d += 16) for (int l = 0; l < 16; ++l) d[l] = 16 * k + l < F ? K.b8[(size_t)(a + 16 * k + l) * NLAG + i] : 0;
    for (int l = 0; l < 16; ++l) d[l] = 16 * k + l < F ? (int8_t)rne(clamp(er[16 * k + l] * 0.05f, -3.0f, 0.0f) * 42.0f) : 0;
    memset(d + 16, 0, (size_t)(PT.pre.Cp - PIN) * 16);
    product(PT.pre, gArena, 1, [&](int o, int, const int32_t *acc) {
      int8_t *q = K.px + ((size_t)k * PX + o) * 16; const float kx = PT.kx[o];
      for (int l = 0; l < 16; ++l) { const float v = fma3((float)acc[l], PT.pre.r[o], PT.pre.b[o]) * kx; q[l] = (int8_t)rne(v > 127.0f ? 127.0f : v > 0 ? v : 0.0f); }
    });
  }
  // forward: from where the step before left it; backward: anew from the last frame there is
  float h[PG];
  memcpy(h, K.ph, sizeof h);
  for (int k = 0; k < nt; ++k) {
    product(PT.fi, K.px + (size_t)k * PX * 16, 1, [&](int o, int, const int32_t *acc) { for (int l = 0; l < 16; ++l) K.pg[l * 3 * PG + o] = fma3((float)acc[l], PT.fi.r[o], PT.fi.b[o]); });
    for (int l = 0; l < 16 && 16 * k + l < F; ++l) {
      cellStep(PT.fh, PT.fhr, PT.fhb, K.pg + l * 3 * PG, h);
      if (16 * k + l == n - 1) memcpy(K.ph, h, sizeof h);
      for (int j = 0; j < PG; ++j) K.po[((size_t)k * 2 * PG + j) * 16 + l] = (int8_t)rne(h[j] * 127.0f);
    }
  }
  memset(h, 0, sizeof h);
  for (int k = nt - 1; k >= 0; --k) {
    product(PT.bi, K.px + (size_t)k * PX * 16, 1, [&](int o, int, const int32_t *acc) { for (int l = 0; l < 16; ++l) K.pg[l * 3 * PG + o] = fma3((float)acc[l], PT.bi.r[o], PT.bi.b[o]); });
    for (int l = 15; l >= 0; --l) {
      if (16 * k + l >= F) continue;
      cellStep(PT.bh, PT.bhr, PT.bhb, K.pg + l * 3 * PG, h);
      for (int j = 0; j < PG; ++j) K.po[((size_t)k * 2 * PG + PG + j) * 16 + l] = (int8_t)rne(h[j] * 127.0f);
    }
  }
  // last layer: what is added to the map and to the frame's weight
  for (int k = 0; k < nt; ++k)
    product(PT.out, K.po + (size_t)k * 2 * PG * 16, 1, [&](int o, int, const int32_t *acc) {
      for (int l = 0; l < 16 && 16 * k + l < F; ++l) {
        const int t = 16 * k + l; const float y = fma3((float)acc[l], PT.out.r[o], PT.out.b[o]);
        if (o == NLAG) { wn[t] = clamp(ws[t] + y, 0.0f, 1.0f); continue; }
        const size_t i = (size_t)(a + t) * NLAG + o;
        const float m0 = (float)K.M0[i] * 6.103515625e-5f, m = clamp(m0 + y, 0.0f, 1.0f), d = m > m0 ? m - m0 : m0 - m;
        if (d > ch[t]) ch[t] = d;
        K.Mm[i] = (int16_t)rne(m * 16384.0f);
      }
    });
  // the switch: by how much there was to clean in the message so far; a message starts half on
  float s = 1.0f;
  if (PT.g1 > 0) {
    float c = K.pcs, w = K.pcw;
    for (int t = 0; t < F; ++t) { c = fma3(ch[t], w0[t], c); w += w0[t]; if (t == n - 1) { K.pcs = c; K.pcw = w; } }
    s = clamp(((c + 15.0f * (PT.g0 + PT.g1)) / (w + 30.0f) - PT.g0) / (PT.g1 - PT.g0), 0.0f, 1.0f);
  }
  float *tap = e2Tap ? (float *)e2Alloc(sizeof(float) * (size_t)F * NLAG) : nullptr;
  if (tap) {
    const float fn[2] = {(float)F, (float)n}; e2Tap("ptn", K.pk, fn, 2); e2Tap("pte", K.pk, er, F); e2Tap("ptw0", K.pk, w0, F);
    for (int i = 0; i < F * NLAG; ++i) tap[i] = (float)qmap(K.A[(size_t)a * NLAG + i]);
    e2Tap("pta", K.pk, tap, F * NLAG);
    for (int i = 0; i < F * NLAG; ++i) tap[i] = (float)K.b8[(size_t)a * NLAG + i];
    e2Tap("ptb", K.pk, tap, F * NLAG);
    for (int i = 0; i < F * NLAG; ++i) tap[i] = (float)K.M0[(size_t)a * NLAG + i] * 6.103515625e-5f;
    e2Tap("ptm0", K.pk, tap, F * NLAG);
  }
  for (int t = 0; t < F; ++t) {
    if (s < 1.0f) { int16_t *m = K.Mm + (size_t)(a + t) * NLAG; const int16_t *m0 = K.M0 + (size_t)(a + t) * NLAG; for (int i = 0; i < NLAG; ++i) m[i] = (int16_t)(m0[i] + rne(s * (float)(m[i] - m0[i]))); }
    K.w[a + t] = fma3(s, wn[t] - w0[t], w0[t]);
  }
  if (tap) {
    for (int i = 0; i < F * NLAG; ++i) tap[i] = (float)K.Mm[(size_t)a * NLAG + i] * 6.103515625e-5f;
    e2Tap("ptm", K.pk, tap, F * NLAG); e2Tap("ptw", K.pk, K.w + a, F);
    e2Free(tap); ++K.pk;
  }
}

// bits for a step of -12..12 (48 cents each) after a step of 0, 1, 2 or more
static const float kRule[3][25] = {
  {7.1f, 12, 12, 12, 7.3f, 12, 7.8f, 12, 4.5f, 12, 11.2f, 6.8f, 0.2f, 6.8f, 11.2f, 12, 4.5f, 12, 7.8f, 12, 7.3f, 12, 12, 12, 7.1f},
  {12, 12, 12, 12, 12, 5.0f, 12, 12, 4.5f, 12, 8.1f, 10.4f, 7.2f, 0.5f, 2.2f, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12},
  {4.7f, 12, 12, 7.8f, 12, 7.3f, 6.3f, 12, 3.9f, 12, 3.3f, 2.7f, 3.5f, 4.2f, 3.7f, 3.8f, 12, 2.1f, 12, 12, 4.9f, 12, 12, 12, 4.4f}};
// K.line, K.vm -> one byte per packet, multiples of O.step: near the voice and cheap to send. Every packet can take one of
// 9 values around the best line; the cost of a value depends on the two before it. Those before K.fixed have theirs
static void cheapLine() {
  enum { N = 9, MOST = XW / 5 + 2 };
  static int16_t Q[N * MOST]; static uint8_t back[N * N * MOST];
  const int p0 = imax(16 * K.s - PAST / 5, 0), p1 = K.last ? K.P : (K.nm + base()) / 5, P = p1 - p0, T = 5 * P;
  const float *line = K.line + 5 * p0 - base(), *vm = K.vm + 5 * p0 - base();
  float c[MOST], d[MOST], e[MOST], mean = 0;
  for (int t = 0; t < T; ++t) mean += line[t] - kLo;
  mean /= (float)T;
  for (int i = 0; i < P; ++i) { c[i] = 0; d[i] = 0.02f * (i && i < P - 1 ? 2.0f : 1.0f) + 1e-6f; e[i] = -0.02f; }
  for (int t = 0; t < T; ++t) {                   // the best straight lines: least squares, voiced frames count
    const int k = imin(t < 2 ? 0 : (t - 2) / 5, P - 2);
    const float g = clamp((float)(t - 2) * 0.2f - (float)k, 0.0f, 1.0f), w = clamp((vm[t] - 0.4f) * 2.5f, 0.0f, 1.0f) + 0.02f, y = line[t] - kLo - mean;
    d[k] += w * (1 - g) * (1 - g); d[k + 1] += w * g * g; e[k] += w * g * (1 - g); c[k] += w * (1 - g) * y; c[k + 1] += w * g * y;
  }
  for (int i = 1; i < P; ++i) { const float q = e[i - 1] / d[i - 1]; d[i] -= q * e[i - 1]; c[i] -= q * c[i - 1]; }
  c[P - 1] /= d[P - 1];
  for (int i = P - 2; i >= 0; --i) c[i] = (c[i] - e[i] * c[i + 1]) / d[i];
  const float st = (float)O.step, u = 1.0f / (kStep * st);
  for (int i = 0; i < P; ++i) {
    const int m = rne((c[i] + mean) * u);
    for (int a = 0; a < N; ++a) Q[N * i + a] = (int16_t)(p0 + i < K.fixed ? K.byte[(p0 + i) & (SENT - 1)] / O.step : imin(imax(m + a - 4, 0), 255 / O.step));
  }
  float cost[N][N];
  auto far = [&](int i, int a, int b) {
    const float qa = (float)Q[N * i + a], dq = (float)(Q[N * (i + 1) + b] - Q[N * i + a]) * 0.2f;
    float s = 0;
    for (int j = 0; j < 5; ++j) {
      const int f = 5 * i + 2 + j;
      const float w = clamp((vm[f] - 0.4f) * 2.5f, 0.0f, 1.0f);
      if (w <= 0) continue;
      float x = (fma3((float)j, dq, qa) * st * kStep - (line[f] - kLo)) * 1200.0f; x = x < 0 ? -x : x; x = x > 200.0f ? 200.0f : x;
      s = fma3(x * x, w, s);
    }
    return s / D.near;
  };
  for (int a = 0; a < N; ++a) for (int b = 0; b < N; ++b) cost[a][b] = far(0, a, b);
  for (int i = 1; i < P - 1; ++i) {
    float nc[N][N];
    for (int a = 0; a < N; ++a) {
      float lead[5]; uint8_t from[5];             // the best way to value a, by the size of the step that led to it
      for (int s = 0; s < 5; ++s) { lead[s] = 1e9f; from[s] = 0; }
      for (int z = 0; z < N; ++z) {
        const int s = imin(imax(Q[N * i + a] - Q[N * (i - 1) + z], -2), 2) + 2;
        if (cost[z][a] < lead[s]) { lead[s] = cost[z][a]; from[s] = (uint8_t)z; }
      }
      for (int b = 0; b < N; ++b) {
        const int s = imin(imax(Q[N * (i + 1) + b] - Q[N * i + a], -12), 12);
        float best = 1e9f; uint8_t f = 0;
        for (int r = 0; r < 5; ++r) {
          const float v = lead[r] + (r >= 2 ? kRule[r - 2][s + 12] : kRule[2 - r][12 - s]);
          if (v < best) { best = v; f = from[r]; }
        }
        back[N * N * i + N * a + b] = f; nc[a][b] = best + far(i, a, b);
      }
    }
    memcpy(cost, nc, sizeof cost);
  }
  int a = 0, b = 0;
  for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) if (cost[i][j] < cost[a][b]) { a = i; b = j; }
  const int end = K.last ? K.P : 16 * K.s + 17;   // what this step needs; the rest comes again
  auto set = [&](int i, int k) {
    const int p = p0 + i;
    if (p < K.fixed || p >= end) return;
    K.byte[p & (SENT - 1)] = (uint8_t)(Q[N * i + k] * O.step); K.voiced[p & (SENT - 1)] = vm[5 * i + 2] > 0.5f;
  };
  for (int i = P - 1; i > 0; --i) { set(i, b); if (i > 1) { const int f = back[N * N * (i - 1) + N * a + b]; b = a; a = f; } else b = a; }
  set(0, b);
  K.fixed = end;
}
static void sendPitch() {
  // each signal needs a little of the one it is made from beyond its own end
  const int ex = (K.fin - 64 * K.s + 32) * 5 / 4, now = ex + base();                     // slow frames with their final sound, in the window and in all
  const bool l = K.last;
  const int nb = l ? ex : ex - 1, nl = l ? ex : nb - 1, nr = l ? ex : nb - 2, no = l ? ex : nr - 1, nd = l ? ex : no - 2, na = l ? ex : nl - 3, nm = l ? ex : nd - 3;
  halve(K.nb, nb); lowpass(K.nl, nl); bumps(K.nr, nr); K.no = no; centred(K.nd, nd);
  repeats(K.low, K.na, na, 3, 1e-4f, K.eLow, now, K.A, K.e);
  repeats(K.od, K.nm, nm, 4, 1e-3f, K.eOd, now, K.Mm, nullptr);
  for (int t = K.na; t < na; ++t) { K.e[t] = 3.01029996f * flog2(K.e[t] * (1.0f / 192.0f) + 1e-12f); K.top = K.e[t] > K.top ? K.e[t] : K.top; }
  for (size_t i = (size_t)K.nm * NLAG; i < (size_t)nm * NLAG; ++i) {
    const int a = K.A[i], b = K.Mm[i];
    K.Mm[i] = (int16_t)((imax(a, 0) + imax(b, 0)) >> 1);
    if (PT.ok) { K.b8[i] = qmap(b); K.M0[i] = K.Mm[i]; }
  }
  K.nb = nb; K.nl = nl; K.nr = nr; K.nd = nd; K.na = na; K.nm = nm;
  for (int t = PAST; t < K.na; ++t) K.w[t] = clamp((K.e[t] - (K.top - 42.0f)) * (1.0f / 18.0f), 0.0f, 1.0f);
  if (PT.ok)                                      // at the end of a recording there can be more than one step's frames
    for (int a = PAST; a < nm; a += S1) { cleanMaps(a, imin(S1, nm - a), imin(nm, a + S1 + PLA)); if (!l) break; }
  decide();
  cheapLine();
  K.pitched = K.last;
}

// ---------------------------------------------------------------- choice
struct Choice {                                   // the radio packet that is being filled
  Odds odds;
  uint8_t *buf; int room, per, col;               // the most bytes and codec packets in one; balance bytes in it (0 or CBYTES)
  int start, count, done;                         // first codec packet, how many are in it, how many of the message have been
  Coder code{nullptr, 0};
  E2Ready ready; void *arg;
};
static void radioDone(Choice &c, bool last) {
  const int n = HEAD + c.col + c.code.end();
  if (c.col) colourBytes(K.cm, CRING, c.start ? 5 * c.start + 2 : 0, last ? K.T + 5 : 5 * (c.start + c.count) + 2, c.buf + HEAD);     // the frames whose middle lies in it
  c.buf[0] = (uint8_t)((c.col ? CO.id : O.id) << 4 | (last ? 8 : 0) | (c.start >> 8 & 7)); c.buf[1] = (uint8_t)c.start; c.buf[2] = (uint8_t)c.count;
  e2SentBytes += n; ++e2SentCuts; c.count = 0;
  if (c.ready) c.ready(c.arg, c.buf, n, last);
}
// numbers of one packet, the pitch wanted for it and whether there is a voice -> its bytes, and into the radio packet; if
// that gets too long, it is sent without them and they begin the next one. more: this is not the last one
static void choosePacket(Choice &c, const float *z, int pitch, bool voiced, bool more, uint8_t *out) {
  Odds &g = c.odds;
  for (;;) {
    if (!c.count) { oddsNew(g); c.start = c.done; c.code = Coder(c.buf + HEAD + c.col, c.room + 24 - HEAD - c.col); }
    const Coder before = c.code;
    oddsPacket(g);
    float spent = 0;
    if (D.rate > 0) D.price = clamp(D.base * fexp2(D.bucket * (1.0f / 96.0f)), 0.12f, 16.0f);     // 96 bits over the aim: twice the price
    for (int k = 0; k <= M.words; ++k) {
      oddsCounts(g);
      float best = 1e30f; int s = 0;
      if (!k) {
        const float w = (voiced ? 1.0f : 0.05f) / D.priceP;
        for (int i = 0; i < g.N; ++i) { const float d = (float)(i * O.step - pitch), v = fma3(d * d, w, 16.0f - flog2((float)g.c[i])); if (v < best) { best = v; s = i; } }
      } else {
        const float *cb = M.cb + (size_t)(k - 1) * 256 * 8, *q = z + 8 * (k - 1), w = 1.0f / (D.unit[k - 1] * D.price);
        for (int i = 0; i < 256; ++i, cb += 8) {
          float d = 0;
          for (int j = 0; j < 8; j += 2) { const float a = cb[j] - q[j], b = cb[j + 1] - q[j + 1]; d = fma3(a, a, d); d = fma3(b, b, d); }
          const float v = fma3(d, w, 16.0f - flog2((float)g.c[i]));
          if (v < best) { best = v; s = i; }
        }
      }
      spent += 16.0f - flog2((float)g.c[s]);
      c.code.put(g.c, s);
      if (!k) s *= O.step;
      out[k] = (uint8_t)s; oddsTell(g, s);
    }
    if (c.count) {
      Coder t = c.code;
      if (HEAD + c.col + t.end() > c.room) { c.code = before; radioDone(c, false); continue; }
    }
    ++c.count; ++c.done;
    if (D.rate > 0) D.bucket = clamp(D.bucket + spent - D.rate * 0.04f, -3.0f * D.rate, 480.0f);   // savings of at most 3 s count
    if (c.count == c.per && more) radioDone(c, false);
    return;
  }
}

// ---------------------------------------------------------------- network
// the slow frames of this step -> 107 values in 8 bits each
static void featJob(void *, int a, int b) {
  const int part = a ? 1 : 0;
  float *x = gScratch[part], *y = x + 1024, *m = y + 1024;                              // 520 values
  const float *kk = D.preI.k, *oo = D.preI.o;
  auto put = [&](int c, int q, float v) { K.z[(size_t)c * ZP + 4 + q] = q8(fma3(v, kk[c], oo[c])); };
  for (int q = a; q < b; ++q) {
    const int t = S1 * K.s + q, f = PAST + q;
    if (t >= K.T) { for (int c = 0; c < 107; ++c) K.z[(size_t)c * ZP + 4 + q] = D.zero[c]; continue; }
    const float *s0 = K.x + 128 * f;
    for (int i = 0; i < 512; ++i) x[i] = s0[i - 192] * gHann512[i] * (1.0f / 256);
    cfft512<false, true>(x, y);
    split1k(y, m);
    const int32_t *k = D.mk; const float *w = D.mw;
    for (int c = 0; c < 64; ++c, k += 2) {
      float s = 0; const float *p = m + k[0];
      for (int i = 0; i < k[1]; ++i) s = fma3(p[i], w[i], s);
      w += k[1]; put(c, q, fln(fma3(s, 100.0f, 3e-3f)));
    }
    memset(x, 0, sizeof(float) * 512);
    for (int i = 0; i < 128; ++i) { const float g = gHann128w[i]; x[2 * i] = s0[i - 32] * g; x[2 * i + 1] = s0[i + 32] * g; }
    cfft512<false, true>(x, y);
    float *m2 = m + 130;
    for (int i = 0; i <= 128; ++i) {
      const int p = (2 * i) & 511, r = (512 - 2 * i) & 511;
      const float zr = y[2 * p], zi = y[2 * p + 1], wr = y[2 * r], wi = -y[2 * r + 1];
      const float ar = zr + wr, ai = zi + wi, br = zi - wi, bi = wr - zr;
      m[i] = 0.5f * fsq(fma3(ar, ar, ai * ai)); m2[i] = 0.5f * fsq(fma3(br, br, bi * bi));
    }
    for (int c = 0; c < 20; ++c, k += 2) {
      float s = 0, s2 = 0; const float *p = m + k[0], *p2 = m2 + k[0];
      for (int i = 0; i < k[1]; ++i) { s = fma3(p[i], w[i], s); s2 = fma3(p2[i], w[i], s2); }
      w += k[1]; put(64 + c, q, fln(fma3(s, 100.0f, 3e-3f))); put(84 + c, q, fln(fma3(s2, 100.0f, 3e-3f)));
    }
    // the pitch, how voiced, and how far the line that is sent is from it
    const int u = imin(t < 2 ? 0 : (t - 2) / 5, K.P - 2);
    const float g = t < 2 ? 0.0f : (float)imin(t - 2 - 5 * u, 5) * 0.2f, b0 = K.byte[u & (SENT - 1)], b1 = K.byte[(u + 1) & (SENT - 1)];
    const float lq = fma3(fma3(g, b1 - b0, b0), kStep, kLo), v = K.v[f] > 1e-12f ? fexp2(0.4f * flog2(K.v[f])) : 0.0f;
    put(104, q, K.f0[f] - k180); put(105, q, 2.0f * v - 1.0f); put(106, q, clamp(12.0f * (K.f0[f] - lq) * v, -3.0f, 3.0f));
  }
}

static void sendNet() {                           // -> 8 numbers for each word of packets 16 s - 10 .. 16 s + 5, in K.w1: [packet][8 * words]
  const int C1 = D.b1[0].C, C2 = D.b2[0].C, W8 = 8 * M.words, T = K.T, P = K.P;
  float *a = K.w0, *b = K.w1;
  int8_t *z = K.z, *zd = K.zd;
  // first layer: slow frames from 80 s - 2 on
  const int f0 = S1 * K.s - 2;
  for (int c = 0; c < 5; ++c) gather(gArena + (size_t)c * D.pre.Cp * 16, z + 16 * c, ZP, 107, 5, 1, D.pre.Cp);
  product(D.pre, gArena, 5, [&](int o, int k, const int32_t *acc) { float *d = a + (size_t)o * MAXWIN + 6 + 16 * k; for (int l = 0; l < 16; ++l) d[l] = fma3((float)acc[l], D.pre.r[o], D.pre.b[o]); });
  for (int c = 0; c < 107; ++c) { int8_t *q = z + (size_t)c * ZP; memmove(q, q + S1, 4); }
  for (int o = 0; o < C1; ++o) for (int t = 0; t < S1; ++t) if (f0 + t < 0 || f0 + t >= T) a[(size_t)o * MAXWIN + 6 + t] = 0;
  for (int i = 0; i < 5; ++i) {
    history(a, K.h1 + (size_t)i * C1 * 6, C1, S1);
    block(D.b1[i], a, MAXWIN, b + 6, MAXWIN, S1, f0 - 3 * (i + 1), T);
    float *q = a; a = b; b = q;
  }
  // 5 slow frames -> one packet, packets from 16 s - 4 on
  const int p0 = PK * K.s - 4;
  for (int c = 0; c < C1; ++c) {
    int8_t *q = zd + (size_t)c * ZD; const float *v = a + (size_t)c * MAXWIN + 6; const float kk = D.downI.k[c], oo = D.downI.o[c];
    for (int t = 0; t < S1; ++t) q[3 + t] = q8(fma3(v[t], kk, oo));
  }
  gather(gArena, zd, ZD, C1, 5, 5, D.down.Cp);
  product(D.down, gArena, 1, [&](int o, int, const int32_t *acc) { float *d = a + (size_t)o * MAXWIN + 6; for (int l = 0; l < 16; ++l) d[l] = p0 + l < 0 || p0 + l >= P ? 0.0f : fma3((float)acc[l], D.down.r[o], D.down.b[o]); });
  for (int c = 0; c < C1; ++c) { int8_t *q = zd + (size_t)c * ZD; memmove(q, q + S1, 3); }
  for (int i = 0; i < 3; ++i) {
    history(a, K.h2 + (size_t)i * C2 * 6, C2, PK);
    block(D.b2[i], a + 2, MAXWIN, b + 6, MAXWIN, PK, p0 - 2 * (i + 1), P);
    float *q = a; a = b; b = q;
  }                                               // an even number of blocks in all: the last one's values are in K.w0
  norm8(D.end, a + 6, MAXWIN, 1, gArena);
  product(D.out, gArena, 1, [&](int o, int, const int32_t *acc) { for (int l = 0; l < 16; ++l) b[l * W8 + o] = fma3((float)acc[l], D.out.r[o], D.out.b[o]); });
}

// ---------------------------------------------------------------- step by step
static void sendStep() {
  if (!K.pitched) {
    { STimer t(E2S_FRONT); sendFront(); if (K.cm) meterFrames(); }
    STimer t(E2S_PITCH); sendPitch();
  }
  if (e2Tap) { const int n = imin(S1, K.T - S1 * K.s); if (n > 0) { e2Tap("f0", K.s, K.f0 + PAST, n); e2Tap("v", K.s, K.v + PAST, n); e2Tap("line", K.s, K.line + PAST, n); e2Tap("vm", K.s, K.vm + PAST, n); } }
  { STimer t(E2S_FEATS); split2(featJob, nullptr, S1 / 2, S1); }
  { STimer t(E2S_NET); sendNet(); }
  {
    STimer t(E2S_CHOICE);
    const int W8 = 8 * M.words;
    for (int l = 0; l < 16; ++l) {
      const int p = PK * K.s - 10 + l;
      if (p < 0 || p >= K.P) continue;
      const float *z = K.w1 + l * W8;
      if (e2Tap) e2Tap("z", p, z, W8);
      uint8_t b[8];
      choosePacket(*K.ch, z, K.byte[p & (SENT - 1)], K.voiced[p & (SENT - 1)], p + 1 < K.P, b);
      if (K.raw) memcpy(K.raw + (size_t)p * (1 + M.words), b, (size_t)(1 + M.words));
      K.sent = p + 1;
    }
  }
  // the window moves on
  STimer t(E2S_FRONT);
  auto move = [](auto *a, int per) { memmove(a, a + (size_t)S1 * per, sizeof(*a) * (size_t)(FW - S1) * per); memset(a + (size_t)(FW - S1) * per, 0, sizeof(*a) * (size_t)S1 * per); };
  move(K.x, 128);
  for (float *a : {K.full, K.low, K.o, K.od}) move(a, HH);
  move(K.A, NLAG); move(K.Mm, NLAG);
  if (PT.ok) { move(K.M0, NLAG); move(K.b8, NLAG); }
  for (float *a : {K.e, K.w, K.va, K.f1, K.rate, K.much, K.f0, K.v, K.line, K.vm}) move(a, 1);
  for (uint8_t *a : {K.p, K.q, K.flag, K.on1, K.was}) move(a, 1);
  memset(K.was + FW - S1, 255, S1);
  for (int *n : {&K.nb, &K.nl, &K.nr, &K.no, &K.nd, &K.na, &K.nm, &K.pn, &K.l1.t, &K.l2.t}) *n -= S1;
  K.nx -= 128 * S1; ++K.s;
}
float e2SendPrice(float price) {
  if (!D.ok) return 0;
  if (price >= 0) D.price = price > 0 ? clamp(price, 0.02f, 50.0f) : D.price0;
  return D.price;
}
// bits per second to aim at (codec packets as packed, without the radio packets' headers): the sender moves its price
// from packet to packet so that a recording with pauses or a cheap voice gets as many bits as any other. 0: fixed price
float e2SendRate(float rate) {
  if (!D.ok) return 0;
  if (rate >= 0) { D.rate = rate; D.bucket = 0; D.base = D.price; if (!rate) D.price = D.base; }
  return D.rate;
}
void e2SendDrop() {
  filterStop();
  for (int i = 0; i < K.nmem; ++i) e2Free(K.mem[i]);
  K = Talk();
}
bool e2SendBegin(int most, E2Ready ready, void *arg, int room, int per, uint8_t *raw) {
  e2SendDrop();
  if (!most) most = ENDLESS;
  if (!e2CanSend() || most < 3 || most > ENDLESS || room < 32 || room > 2048 || per < 1 || per > 255) return false;
  for (int64_t &u : e2SendUs) u = 0;
  for (int64_t &u : e2Us) u = 0;
  e2Macs = 0; e2SentBytes = 0; e2SentCuts = 0; D.bucket = 0;
  const int C1 = D.b1[0].C, C2 = D.b2[0].C;
  bool ok = true;
  auto get = [&](auto *&p, size_t n) { p = (std::remove_reference_t<decltype(p)>)zalloc(sizeof(*p) * n); if (p) K.mem[K.nmem++] = p; else ok = false; };
  get(K.pw, BLOCKS); get(K.open, BLOCKS); get(K.byte, SENT); get(K.voiced, SENT);
  get(K.x, 128 * FW);
  for (float **a : {&K.full, &K.low, &K.o, &K.od}) get(*a, HH * FW);
  get(K.A, NLAG * FW); get(K.Mm, NLAG * FW); get(K.back, NLAG * FW);
  if (PT.ok) { get(K.M0, NLAG * FW); get(K.b8, NLAG * FW); get(K.px, (PMOST / 16) * PX * 16 + 64); get(K.po, (PMOST / 16) * 2 * PG * 16 + 64); get(K.pg, 16 * 3 * PG); }
  for (float **a : {&K.e, &K.w, &K.va, &K.f1, &K.rate, &K.much, &K.f0, &K.v, &K.line, &K.vm}) get(*a, FW);
  for (uint8_t **a : {&K.p, &K.q, &K.was, &K.flag, &K.on1}) get(*a, FW);
  get(K.z, 107 * ZP); get(K.zd, (size_t)C1 * ZD);
  get(K.w0, (size_t)imax(C1, C2) * MAXWIN); get(K.w1, (size_t)imax(C1, C2) * MAXWIN);
  get(K.h1, 5 * C1 * 6); get(K.h2, 3 * C2 * 6);
  uint8_t *buf; get(buf, (size_t)room + 24); get(K.ch, 1);
  const bool tint = e2Colour && CO.ok && room >= 32 + CBYTES;
  if (tint) get(K.cm, (size_t)CRING * CFR);
  Filter *clean = nullptr; int16_t *in = nullptr; float *out = nullptr;
  if (e2Filter && N.ok) { get(clean, 1); get(in, KEPT); get(out, KEPT); }
  if (!ok) { e2Log("! out of memory for a recording\n"); e2SendDrop(); return false; }
  memset(K.was, 255, FW); memset(K.hist, 0, sizeof K.hist); memset(K.v1, 0, sizeof K.v1); memset(K.v2, 0, sizeof K.v2);
  for (int c = 0; c < 107; ++c) memset(K.z + (size_t)c * ZP, D.zero[c], ZP);
  for (int c = 0; c < C1; ++c) memset(K.zd + (size_t)c * ZD, q8(D.downI.o[c]), ZD);
  Choice &c = *K.ch;
  c.buf = buf; c.room = room; c.per = per; c.col = tint ? CBYTES : 0; c.ready = ready; c.arg = arg;
  K.on = true; K.most = most; K.raw = raw; K.nx = 128 * PAST;
  if (clean) filterStart(clean, in, out);
  return true;
}
static void taken(const float *x, int n) {        // clean sound into the window, at most what still fits
  { STimer t(E2S_FRONT); take(x, n); }
  if (K.nx == 128 * XW) sendStep();
}
// sound through the filter; end: nothing comes after it, all of it has to be through
static void filtered(const int16_t *x, int n, bool end) {
  const int all = gFilter->got + n;
  for (;;) {
    const float *y; const int k = filterPut(x, n), c = imin(filterHave(y), 128 * XW - K.nx);
    x += k; n -= k;
    if (end && !n) gFilter->all = all;
    if (c > 0) {
      if (e2Tap) e2Tap("clean", K.chunk++, y, c);
      taken(y, c); filterTaken(c);
    }
    if (end ? gFilter->used == all : !n && !k && c <= 0) return;
    if (k || c > 0) continue;
    STimer t(E2S_FILTER);                         // the filter has to work first
    while (filterStep()) {}
  }
}
int e2SendFeed(const int16_t *x, int n) {
  if (!K.on) return -1;
  n = imin(n, 640 * K.most - K.got);
  K.got += n;
  if (gFilter) {
    filtered(x, n, false);
    { STimer t(E2S_FILTER); while (filterStep()) {} }
    filtered(nullptr, 0, false);
    return K.sent;
  }
  while (n > 0) {
    float y[256];
    const int k = imin(imin(n, 256), 128 * XW - K.nx);
    for (int i = 0; i < k; ++i) y[i] = (float)x[i] * 3.0517578125e-5f;
    x += k; n -= k; taken(y, k);
  }
  return K.sent;
}
int e2SendEnd() {
  const int P = K.on ? K.got / 640 : 0;
  if (P >= 3) {
    if (gFilter) filtered(nullptr, 0, true);
    K.last = true; K.P = P; K.T = 5 * P;
    const int nx = 128 * (K.T - base());
    memset(K.x + nx, 0, sizeof(float) * (128 * FW - nx));
    while (PK * K.s - 10 < P) sendStep();
    radioDone(*K.ch, true);
  }
  e2SendDrop();
  return P >= 3 ? P : 0;
}
int e2Encode(const int16_t *x, int n, E2Ready ready, void *arg, int room, int per, uint8_t *raw) {
  if (!e2SendBegin(n / 640, ready, arg, room, per, raw)) return 0;
  e2SendFeed(x, n);
  return e2SendEnd();
}
