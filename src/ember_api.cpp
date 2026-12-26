// Ember voice codec. Copyright (c) 2026 LowMesh LLC.
// SPDX-License-Identifier: CC-BY-NC-4.0
//
// The plain C interface of ember.h around the engine (e2_engine.cpp), for a PC or a phone.
//
// The engine keeps its state in globals and wants one caller at a time. A program may send from one thread while it
// decodes a received message on another, so everything here takes one lock, and decoding waits while a message is
// being sent (the sender's noise filter owns the engine's work memory until the message ends).
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#define EMBER_BUILD
#include "ember.h"
#include "e2_engine.h"
#ifdef __ANDROID__
#include <android/log.h>
#endif

#if defined(_WIN32)
#include <malloc.h>
static void *aligned(size_t n) { return _aligned_malloc(n, 64); }
static void unaligned(void *p) { _aligned_free(p); }
#else
static void *aligned(size_t n) { void *p = nullptr; return posix_memalign(&p, 64, n) ? nullptr : p; }
static void unaligned(void *p) { free(p); }
#endif

// ---------------------------------------------------------------- what the engine asks for
void *e2Alloc(size_t bytes) { return aligned((bytes + 63) & ~(size_t)63); }
void e2Free(void *p) { unaligned(p); }
int64_t e2Micros() {
  return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void e2Log(const char *fmt, ...) {
  va_list a; va_start(a, fmt);
#ifdef __ANDROID__
  __android_log_vprint(ANDROID_LOG_INFO, "ember", fmt, a);
#else
  vfprintf(stderr, fmt, a);
#endif
  va_end(a);
}

// ---------------------------------------------------------------- one caller at a time
static std::mutex gLock;
static std::condition_variable gFree;
static bool gSending = false;          // between ember_send_begin and ember_send_end / ember_send_drop
static int64_t gSendTouch = 0;         // when the sender was last fed
static std::vector<uint8_t> gSent;     // radio packets of the message being sent that the caller has not taken yet

// Radio packets of 3 s at most (75 codec packets of 40 ms) and 240 bytes, unless ember_packets says otherwise
static int gRoom = 240, gPer = 75;
// A send that was never ended (its caller went away in the middle) must not block receiving for ever
static const int64_t STALE_US = 10 * 1000000LL;

static void keep(void *arg, const uint8_t *p, int bytes, bool) {
  std::vector<uint8_t> &v = *(std::vector<uint8_t> *)arg;
  v.push_back((uint8_t)bytes); v.push_back((uint8_t)(bytes >> 8)); v.insert(v.end(), p, p + bytes);
}
// with the lock held: wait until no message is being sent
static void waitForSender(std::unique_lock<std::mutex> &l) {
  while (gSending) {
    if (e2Micros() - gSendTouch > STALE_US) { e2SendDrop(); gSending = false; gSent.clear(); break; }
    gFree.wait_for(l, std::chrono::milliseconds(200));
  }
}
static void sendSettings(float rate, int filter) {
  e2Filter = filter;
  e2SendRate(0); e2SendPrice(0); e2SendRate(rate > 0 ? rate : 0);
}

// ---------------------------------------------------------------- the model
static uint8_t *gModel = nullptr;
static int8_t *gArena = nullptr;
static bool gReady = false;

int ember_model_loaded(void) { std::lock_guard<std::mutex> l(gLock); return gReady ? 1 : 0; }
uint8_t *ember_model_room(int bytes) {
  std::lock_guard<std::mutex> l(gLock);
  if (gReady || bytes <= 0) return nullptr;
  if (gModel) unaligned(gModel);
  gModel = (uint8_t *)aligned((size_t)bytes + 64);
  return gModel;
}
int ember_model_ready(int bytes) {
  std::lock_guard<std::mutex> l(gLock);
  if (gReady) return 1;
  if (!gModel) return 0;
  const size_t arena = 160 * 1024;
  if (!gArena) gArena = (int8_t *)aligned(arena);
  if (!gArena) return 0;
  e2Init(gArena, arena);
  if (!e2LoadAt(gModel, (size_t)bytes, 0)) return 0;
  gReady = e2CanSend() && e2CanReceive() && e2CanPack();
  return gReady ? 1 : 0;
}

int ember_packets(int room, int per) {
  std::lock_guard<std::mutex> l(gLock);
  if (room < 32 || room > 2048 || per < 1 || per > 255) return 0;
  gRoom = room; gPer = per;
  return 1;
}

// ---------------------------------------------------------------- sending while the recording goes on
int ember_send_begin(float rate, int filter) {
  std::unique_lock<std::mutex> l(gLock);
  if (!gReady) return 0;
  if (gSending) { e2SendDrop(); gSending = false; }
  gSent.clear();
  sendSettings(rate, filter);
  if (!e2SendBegin(0, keep, &gSent, gRoom, gPer, nullptr)) return 0;
  gSending = true; gSendTouch = e2Micros();
  return 1;
}
int ember_send_feed(const int16_t *x, int n) {
  std::lock_guard<std::mutex> l(gLock);
  if (!gSending) return -1;
  gSendTouch = e2Micros();
  if (n > 0) e2SendFeed(x, n);
  return (int)gSent.size();
}
int ember_send_end(void) {
  std::lock_guard<std::mutex> l(gLock);
  if (!gSending) return -1;
  const int packets = e2SendEnd();
  gSending = false;
  gFree.notify_all();
  return packets;
}
void ember_send_drop(void) {
  std::lock_guard<std::mutex> l(gLock);
  if (gSending) { e2SendDrop(); gSending = false; }
  gSent.clear();
  gFree.notify_all();
}
int ember_send_take(uint8_t *out, int cap) {
  std::lock_guard<std::mutex> l(gLock);
  // only whole radio packets leave, so that a full `out` never cuts one in two
  size_t n = 0;
  while (n + 2 <= gSent.size()) {
    const size_t one = 2 + (size_t)(gSent[n] | gSent[n + 1] << 8);
    if (n + one > gSent.size() || n + one > (size_t)cap) break;
    n += one;
  }
  if (n) { memcpy(out, gSent.data(), n); gSent.erase(gSent.begin(), gSent.begin() + (long)n); }
  return (int)n;
}

// ---------------------------------------------------------------- a whole recording at once
int ember_encode(const int16_t *x, int n, float rate, int filter, uint8_t *out, int cap, int32_t *info) {
  std::unique_lock<std::mutex> l(gLock);
  if (!gReady) return -1;
  waitForSender(l);
  sendSettings(rate, filter);
  std::vector<uint8_t> radio;
  const int64_t t0 = e2Micros();
  const int packets = e2Encode(x, n, keep, &radio, gRoom, gPer, nullptr);
  if (!packets || (int)radio.size() > cap) return -1;
  memcpy(out, radio.data(), radio.size());
  if (info) { info[0] = packets; info[1] = e2SentBytes; info[2] = e2SentCuts; info[3] = (int32_t)(e2Micros() - t0); }
  return (int)radio.size();
}

// ---------------------------------------------------------------- receiving
int ember_packet_info(const uint8_t *packet, int bytes, int *start, int *count, int *last) {
  std::lock_guard<std::mutex> l(gLock);
  if (!gReady) return 0;
  int s = 0, c = 0; bool e = false;
  if (!e2Header(packet, bytes, &s, &c, &e)) return 0;
  if (start) *start = s;
  if (count) *count = c;
  if (last) *last = e ? 1 : 0;
  return 1;
}
int ember_samples(const uint8_t *radio, int bytes) {
  std::lock_guard<std::mutex> l(gLock);
  if (!gReady) return 0;
  // Where the receiver will put each radio packet (as `collect` in e2_arrive.inl does): the start nearest to the
  // newest one so far.
  std::vector<std::pair<int, int>> span;           // codec packets [from, to)
  int top = 0;
  for (int i = 0; i + 2 <= bytes;) {
    const int n = radio[i] | radio[i + 1] << 8;
    if (i + 2 + n > bytes) break;
    int at = 0, count = 0; bool last = false;
    if (e2Header(radio + i + 2, n, &at, &count, &last)) {
      if (!span.empty()) { const int d = (at - top) & 2047; at = top + (d < 1024 ? d : d - 2048); }
      if (span.empty() || at > top) top = at;
      span.push_back(std::make_pair(at, at + count));
    }
    i += 2 + n;
  }
  if (span.empty()) return 0;
  std::sort(span.begin(), span.end());
  // 640 samples for each codec packet that is there, and for the made-up ones that bridge a hole (16 at most for
  // each hole, none in front of the first packet); one piece more to be on the safe side
  int64_t packets = 0; int pos = 0; bool any = false;
  for (const std::pair<int, int> &s : span) {
    if (s.second <= pos) continue;
    if (s.first > pos) { if (any) packets += std::min(s.first - pos, 16); pos = s.first; }
    packets += s.second - pos; pos = s.second; any = true;
  }
  return (int)std::min<int64_t>(packets * 640 + E2_PIECE, INT32_MAX);
}
int ember_decode(const uint8_t *radio, int bytes, int16_t *out, int cap, int32_t *info) {
  std::unique_lock<std::mutex> l(gLock);
  if (!gReady) return -1;
  waitForSender(l);
  const int64_t t0 = e2Micros();
  if (!e2Open()) return -1;
  int added = 0;
  for (int i = 0; i + 2 <= bytes;) {
    const int n = radio[i] | radio[i + 1] << 8;
    if (i + 2 + n > bytes) break;
    if (e2Add(radio + i + 2, n)) ++added;
    i += 2 + n;
  }
  if (!added) { e2End(); return -1; }
  std::vector<float> piece(E2_PIECE);
  int got = 0, n; bool closed = false;
  for (;;) {
    n = e2Next(piece.data());
    if (n == E2_MORE && !closed) { e2Close(); closed = true; continue; }
    if (n <= 0) break;
    for (int k = 0; k < n && got < cap; ++k) {
      const float v = piece[(size_t)k] * 32767.0f;
      out[got++] = (int16_t)(v > 32767.0f ? 32767 : v < -32768.0f ? -32768 : v);
    }
  }
  const int lost = e2Lost;
  e2End();
  if (info) { info[0] = (int32_t)(e2Micros() - t0); info[1] = lost; }
  return n < 0 ? -1 : got;
}
