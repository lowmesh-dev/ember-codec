// Ember voice codec. Copyright (c) 2026 LowMesh LLC.
// SPDX-License-Identifier: CC-BY-NC-4.0
// Balance bytes (part of e2_engine.cpp, see e2_engine.h): 6 bytes in a radio packet, right behind its 3 header bytes, say
// how loud each of 12 bands of the sender's sound was over the stretch the radio packet holds (4 bits each, steps of
// 2 dB around a usual voice). The receiver measures the same bands of its own output while it plays and moves every band
// towards the level that was sent, 8 dB at most. Why: at few bits per second the words come through, but the long-run
// balance of a voice drifts (deeper, duller); these bytes bring it back, whatever the model is.
// A model file that has the arrays "o.col.*" can do it; radio packets with the bytes carry another model number.
//
// Both sides look at the sound in frames of 512 samples, 128 apart; frame j ends in front of sample 128 j.

enum { CB = 12, CBYTES = 6, CFR = CB + 1 };
struct Colour {
  bool ok = false;
  int id = 0;                                     // model number of radio packets with the bytes
  const int32_t *edge = nullptr;                  // [CB + 1]: first bin of each band
  const float *usual = nullptr, *at = nullptr;    // [CB] dB; [257]: where each bin lies between the bands' middles (0 .. CB - 1)
  float step = 2, most = 8, loud = 1412.5f, floor = 1e-3f, front = 0.9f, start = 0.5f, carry = 1;
};
static Colour CO;
int e2Colour = 1;                                 // 0: the sender leaves the bytes out, from the next e2SendBegin on
bool e2CanColour() { return CO.ok; }

static void dropColour() { CO = Colour(); }
static void loadColour(File &f) {
  if (!f.has("o.col.id")) return;
  Colour c;
  c.id = f.i("o.col.id", 1)[0]; c.edge = f.i("o.col.edge", CB + 1); c.usual = f.f("o.col.usual", CB); c.at = f.f("o.col.at", BINS);
  const float *s = f.f("o.col.set", 7);
  if (f.bad) return;
  c.step = s[0]; c.most = s[1]; c.loud = s[2]; c.floor = s[3]; c.front = s[4]; c.start = s[5]; c.carry = s[6];
  bool good = c.id >= 1 && c.id <= 14 && c.id != O.id && c.edge[0] >= 0 && c.edge[CB] <= BINS && c.step > 0;
  for (int i = 0; i < CB; ++i) good = good && c.edge[i] < c.edge[i + 1];
  for (int b = 0; b < BINS; ++b) good = good && c.at[b] >= 0 && c.at[b] <= (float)(CB - 1);
  if (!good) { e2Log("! model file: balance bytes the engine does not know\n"); return; }
  c.ok = true; CO = c;
}
static int headBytes(const uint8_t *packet, int bytes) {
  if (!e2CanPack() || bytes < HEAD || !packet[2]) return 0;
  const int id = packet[0] >> 4;
  return id == O.id ? HEAD : CO.ok && id == CO.id && bytes >= HEAD + CBYTES ? HEAD + CBYTES : 0;
}

// two frames at once: a = s0[0 .. 511], b = s1[0 .. 511] -> their spectra's halves in y (cfft512 of a + i b; x, y: 1024 floats each)
INL void twoFrames(const float *s0, const float *s1, float *x, float *y) {
  for (int t = 0; t < NFFT; ++t) { const float w = gHann512[t]; x[2 * t] = s0[t] * w; x[2 * t + 1] = s1[t] * w; }
  cfft512<false, false>(x, y);
}
// bin b of both: (2 re, 2 im) of each
INL void twoBins(const float *y, int b, float &ar, float &ai, float &br, float &bi) {
  const int c = (NFFT - b) & (NFFT - 1);
  const float zr = y[2 * b], zi = y[2 * b + 1], wr = y[2 * c], wi = y[2 * c + 1];
  ar = zr + wr; ai = zi - wi; br = zi + wi; bi = wr - zr;
}
// -> energy of each band and of all bins, for both frames: e0, e1 [CFR]
static void twoLevels(const float *y, float *e0, float *e1) {
  float a0 = 0, a1 = 0;
  int band = -1;
  for (int i = 0; i < CFR; ++i) e0[i] = e1[i] = 0;
  for (int b = 0; b < BINS; ++b) {
    while (band < CB && b >= CO.edge[band + 1]) ++band;
    float ar, ai, br, bi; twoBins(y, b, ar, ai, br, bi);
    const float p0 = 0.25f * fma3(ar, ar, ai * ai), p1 = 0.25f * fma3(br, br, bi * bi);
    a0 += p0; a1 += p1;
    if (band >= 0 && band < CB) { e0[band] += p0; e1[band] += p1; }
  }
  e0[CB] = a0; e1[CB] = a1;
}
// frames (rows of CFR, row j at j % ring) j0 .. j1 - 1 -> the bytes for them
static void colourBytes(const float *rows, int ring, int j0, int j1, uint8_t *out) {
  float top = 0, all = 0, sum[CB] = {}, l[CB];
  int n = 0;
  for (int j = j0; j < j1; ++j) {
    const float *r = rows + (size_t)(j & (ring - 1)) * CFR;
    float e = 0;
    for (int i = 0; i < CB; ++i) e += r[i];
    top = e > top ? e : top; all = r[CB] > all ? r[CB] : all;
  }
  memset(out, 0x88, CBYTES);                      // nothing but silence in it: a usual voice
  if (j1 <= j0 || all < CO.loud * 1e-5f) return;
  for (int j = j0; j < j1; ++j) {                 // the frames within 30 dB of the loudest
    const float *r = rows + (size_t)(j & (ring - 1)) * CFR;
    float e = 0;
    for (int i = 0; i < CB; ++i) e += r[i];
    if (e > top * CO.floor) { ++n; for (int i = 0; i < CB; ++i) sum[i] += r[i]; }
  }
  if (!n) return;
  float m = 0;
  for (int i = 0; i < CB; ++i) { l[i] = fdb(sum[i] / (float)n + 1e-12f); m += l[i]; }
  m *= 1.0f / CB;
  for (int i = 0; i < CB; ++i) l[i] -= m;
  l[0] += CO.front;                               // the lowest band as it was before the input filter
  m = CO.front * (1.0f / CB);
  for (int i = 0; i < CB; ++i) {
    int q = rne((l[i] - m - CO.usual[i]) / CO.step);
    q = (q < -8 ? -8 : q > 7 ? 7 : q) + 8;
    out[i >> 1] = (uint8_t)(i & 1 ? (out[i >> 1] & 0xf0) | q : q << 4 | (out[i >> 1] & 0x0f));
  }
}

// ---------------------------------------------------------------- receiver: the equaliser inside the decoder
// The decoder builds its sound from spectra of frames like these anyway (16 at a time, 128 ms). Each block's spectra are
// multiplied by the correction that follows from all that this radio packet has sounded like before the block, and are
// counted for the next one: no transform more, no delay. A message begins as if `start` seconds of the wanted sound had
// been heard, a further radio packet as if `carry` seconds had, at the correction the last one ended with.
struct Equal {
  bool on = false;
  int from = -1, packets = 0;                     // the radio packet the last block belonged to
  float a[CB] = {}, g[CB] = {};                   // its bands' energy so far; the last correction in dB (average 0)
  float gain[BINS];                               // factor for every bin, for the block that comes
};
// before a block: col, from: the balance bytes of the radio packet its first frame belongs to, and where that one began
static void equalBlock(Equal &q, const uint8_t *col, int from) {
  float want[CB], l[CB], m = 0;
  for (int i = 0; i < CB; ++i) want[i] = fma3((float)((i & 1 ? col[i >> 1] : col[i >> 1] >> 4) & 15) - 8.0f, CO.step, CO.usual[i]);
  if (from != q.from || !q.packets) {             // a radio packet begins
    float p[CB], s = 0;
    for (int i = 0; i < CB; ++i) { p[i] = fexp((want[i] - q.g[i]) * 0.230258509299405f); s += p[i]; }
    const float k = (q.packets ? CO.carry : CO.start) * 125.0f * CO.loud / s;
    for (int i = 0; i < CB; ++i) q.a[i] = k * p[i];
    q.from = from; ++q.packets;
  }
  for (int i = 0; i < CB; ++i) { l[i] = fdb(q.a[i] + 1e-12f); m += l[i]; }
  m *= 1.0f / CB;
  float gm = 0, was = 0, is = 0;
  for (int i = 0; i < CB; ++i) { const float d = want[i] - (l[i] - m); q.g[i] = d < -CO.most ? -CO.most : d > CO.most ? CO.most : d; gm += q.g[i]; }
  gm *= 1.0f / CB;
  for (int i = 0; i < CB; ++i) { q.g[i] -= gm; was += q.a[i]; is = fma3(q.a[i], fexp(q.g[i] * 0.230258509299405f), is); }
  const float shift = -fdb(is / was);             // what was counted so far keeps its loudness
  float lin[CB];
  for (int i = 0; i < CB; ++i) lin[i] = (q.g[i] + shift) * 0.115129254649702f;          // ln of the factor
  for (int b = 0; b < BINS; ++b) {
    const float u = CO.at[b]; int i = (int)u; i = i > CB - 2 ? CB - 2 : i;
    q.gain[b] = fexp(fma3(lin[i + 1] - lin[i], u - (float)i, lin[i]));
  }
  if (e2Tap) e2Tap("eqg", q.packets, q.g, CB);
}
