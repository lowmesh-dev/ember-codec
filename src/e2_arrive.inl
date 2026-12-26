// Ember voice codec. Copyright (c) 2026 LowMesh LLC.
// SPDX-License-Identifier: CC-BY-NC-4.0
// Radio packets as they come in (part of e2_engine.cpp, see e2_engine.h): in any order, some twice, some never. Each one
// is unpacked only when its sound is due, so the first sound does not wait for all of a long one.
//
// What was lost leaves a hole. The networks get made-up packets for it, at most BRIDGE (the rest of the time is left out):
// their words lie on a straight line between those before and behind the hole, and the sound falls away towards its middle.

enum {
  PACKS = 64,                                     // codec packets in sight: from 10 before a piece to 44 from its start
  MAXW = 16, BRIDGE = 16,                         // words in a packet at most; longest bridge (0.64 s)
  TURN = 2048,                                    // the start in a radio packet counts modulo this
};
struct Pack {                                     // a codec packet on its way through the receiver
  float pitch, u;                                 // the words lie at (1 - u) w[0] + u w[1]; of real packets u is 0
  uint8_t w[2][MAXW];
  uint8_t in, hole;                               // a made-up one: number `in` of the `hole` ones in a row
  uint16_t left;                                  // so many are left out before it
  uint8_t col[CBYTES], tinted;                    // its radio packet's balance bytes, if it had them
  int from;                                       // where its radio packet began
};
struct Radio {                                    // a radio packet that waits; its bytes lie right behind this
  Radio *next;
  int at, count, bytes;                           // its first codec packet, counted from the start of the message; how many
  bool last, plain, tinted;                       // the message ends with it; it holds codec packets as they are (e2Begin); with balance bytes
  uint8_t col[CBYTES];
  uint8_t *data() { return (uint8_t *)(this + 1); }
};
static Radio *gInbox;                             // new ones, the latest first: e2Add may run in another task than e2Next
struct Arrivals {
  Radio *queue = nullptr, *cur = nullptr;         // in their order; the one being unpacked
  int at = 0, pos = 0;                            // next codec packet inside of it; next one that is wanted
  int top = 0, end = -1;                          // newest start; where the message ends, once known
  bool any = false, closed = false, tinted = false;
  uint8_t col[CBYTES] = {}; int from = 0;         // of the radio packet being unpacked
  Odds *g = nullptr; Decoder d{nullptr, 0};
};
static Arrivals A;
int e2Lost, e2Pause, e2PauseAt;

static void arrivalsDrop() {
  for (Radio *r = __atomic_exchange_n(&gInbox, (Radio *)nullptr, __ATOMIC_ACQUIRE); r;) { Radio *n = r->next; e2Free(r); r = n; }
  for (Radio *r = A.queue; r;) { Radio *n = r->next; e2Free(r); r = n; }
  if (A.cur) e2Free(A.cur);
  if (A.g) e2Free(A.g);
  A = Arrivals();
}
static bool post(const uint8_t *d, int bytes, int at, int count, bool last, bool plain, const uint8_t *col) {
  Radio *r = (Radio *)e2Alloc(sizeof(Radio) + (size_t)bytes);
  if (!r) { e2Log("! out of memory for a radio packet\n"); return false; }
  r->at = at; r->count = count; r->bytes = bytes; r->last = last; r->plain = plain; r->tinted = col != nullptr;
  if (col) memcpy(r->col, col, CBYTES);
  memcpy(r->data(), d, (size_t)bytes);
  r->next = __atomic_load_n(&gInbox, __ATOMIC_RELAXED);
  while (!__atomic_compare_exchange_n(&gInbox, &r->next, r, true, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
  return true;
}
static void collect() {                           // the inbox into the queue
  Arrivals &a = A;
  Radio *in = __atomic_exchange_n(&gInbox, (Radio *)nullptr, __ATOMIC_ACQUIRE), *r = nullptr;
  while (in) { Radio *n = in->next; in->next = r; r = in; in = n; }                     // the first one first
  while (r) {
    Radio *const after = r->next;
    if (!r->plain && a.any) {                     // the start nearest to the newest one that fits
      const int d = (r->at - a.top) & (TURN - 1);
      r->at = a.top + (d < TURN / 2 ? d : d - TURN);
    }
    if (!a.any || r->at > a.top) a.top = r->at;
    a.any = true;
    Radio **p = &a.queue;
    while (*p && ((*p)->at < r->at || ((*p)->at == r->at && (*p)->count > r->count))) p = &(*p)->next;
    if (r->at + r->count <= a.pos || (*p && (*p)->at == r->at && (*p)->count == r->count)) e2Free(r);      // too late, or there already
    else { if (r->last) a.end = r->at + r->count; r->next = *p; *p = r; }
    r = after;
  }
}
// codec packet a.pos -> to; false: it is not there
static bool fetch(uint8_t *to) {
  Arrivals &a = A;
  const size_t per = 1 + (size_t)M.words;
  for (;;) {
    if (!a.cur) {
      while (a.queue && a.queue->at + a.queue->count <= a.pos) { Radio *r = a.queue; a.queue = r->next; e2Free(r); }
      if (!a.queue || a.queue->at > a.pos) return false;
      a.cur = a.queue; a.queue = a.cur->next; a.at = a.cur->at;
      a.tinted = a.cur->tinted; a.from = a.cur->at; memcpy(a.col, a.cur->col, CBYTES);
      if (!a.cur->plain) { a.d = Decoder(a.cur->data(), a.cur->bytes); oddsNew(*a.g); }
    }
    Radio &r = *a.cur;
    if (r.plain) { a.at = a.pos; memcpy(to, r.data() + (size_t)(a.pos - r.at) * per, per); } else unpackOne(*a.g, a.d, to);
    const bool it = a.at++ == a.pos;
    if (a.at == r.at + r.count) { e2Free(a.cur); a.cur = nullptr; }
    if (it) { ++a.pos; return true; }
  }
}
static void real(Pack &p, const uint8_t *b) {
  p = Pack(); p.pitch = (float)b[0];
  p.tinted = A.tinted; p.from = A.from; memcpy(p.col, A.col, CBYTES);
  for (int g = 0; g < M.words; ++g) p.w[0][g] = p.w[1][g] = b[1 + g];
}
enum { HERE, OVER, LATER };
// the next packet, or a bridge and the packet behind it, into ring[have ..]; now: do not wait for what is missing
static int nextPacket(Pack *ring, int &have, bool now, bool &torn) {
  Arrivals &a = A;
  uint8_t b[1 + MAXW];
  torn = false;
  if (a.pos == a.end) return OVER;
  if (fetch(b)) { real(ring[have & (PACKS - 1)], b); ++have; return HERE; }
  if (!a.queue) { torn = a.closed; return a.closed ? OVER : LATER; }
  if (!now && !a.closed) return LATER;
  const int miss = a.queue->at - a.pos, h = have ? imin(miss, BRIDGE) : 0;
  e2Lost += miss; a.pos += miss; torn = !have;
  if (!fetch(b)) return LATER;                    // cannot be: it lies in the queue
  Pack next; real(next, b);
  if (h) {
    const Pack before = ring[(have - 1) & (PACKS - 1)];
    for (int k = 0; k < h; ++k, ++have) {
      Pack &p = ring[have & (PACKS - 1)];
      p = next; memcpy(p.w[0], before.w[0], MAXW);
      p.u = (float)(k + 1) / (float)(h + 1); p.pitch = fma3(next.pitch - before.pitch, p.u, before.pitch);
      p.in = (uint8_t)k; p.hole = (uint8_t)h; p.left = (uint16_t)(k == h / 2 ? miss - h : 0);
    }
  }
  ring[have & (PACKS - 1)] = next; ++have;
  return HERE;
}

bool e2Header(const uint8_t *packet, int bytes, int *start, int *count, bool *last) {
  if (!headBytes(packet, bytes)) return false;
  if (start) *start = (packet[0] & 7) << 8 | packet[1];
  if (count) *count = packet[2];
  if (last) *last = packet[0] >> 3 & 1;
  return true;
}
bool e2Add(const uint8_t *packet, int bytes) {
  int start, count; bool last;
  const int h = headBytes(packet, bytes);
  return e2Receiving() && e2Header(packet, bytes, &start, &count, &last) && post(packet + h, bytes - h, start, count, last, false, h > HEAD ? packet + HEAD : nullptr);
}
void e2Close() { __atomic_store_n(&A.closed, true, __ATOMIC_RELEASE); }
