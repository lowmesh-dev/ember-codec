/* Ember voice codec. Copyright (c) 2026 LowMesh LLC.
 * SPDX-License-Identifier: CC-BY-NC-4.0
 *
 * A plain C interface to the Ember engine, for programs on a PC or a phone (C, C++, Python ctypes, dart:ffi, ...).
 *
 * Sound is 16-bit, mono, 16 kHz. A coded message is a row of radio packets, each with its length in front of it
 * (2 bytes, low byte first). A radio packet reads alone: it can travel as one LoRa packet, and a receiver plays a
 * message also when some of them never came. docs/FORMAT.md describes the bytes.
 *
 * The engine keeps its state in globals: one model, one message being sent and one being decoded at a time. All
 * functions here take one lock, so they may be called from several threads; decoding waits while a message is
 * being sent.
 */
#ifndef EMBER_H
#define EMBER_H
#include <stdint.h>

#if defined(_WIN32) && defined(EMBER_SHARED)
#  ifdef EMBER_BUILD
#    define EMBER_API __declspec(dllexport)
#  else
#    define EMBER_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) && defined(EMBER_SHARED)
#  define EMBER_API __attribute__((visibility("default")))
#else
#  define EMBER_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- the model -------------------------------------------------------------------------------------------- */
/* Memory for the model file: copy the file's bytes there, then call ember_model_ready with the same size.
 * NULL: a model is in use already, or no memory. */
EMBER_API uint8_t *ember_model_room(int bytes);
/* -> 1: the model can send and receive; 0: not a model file of this engine */
EMBER_API int ember_model_ready(int bytes);
/* 1: a model is loaded */
EMBER_API int ember_model_loaded(void);

/* ---- settings ----------------------------------------------------------------------------------------------- */
/* Limits of a radio packet, from the next message on: `room` bytes at most (32..2048, default 240; a LoRa packet holds 255), `per` codec
 * packets of 40 ms at most (1..255, default 75 = 3 s). Fewer in one: it leaves sooner and a lost one hurts less,
 * but each one costs 3 bytes of header and starts without knowing what was said before. -> 1: accepted */
EMBER_API int ember_packets(int room, int per);

/* ---- a whole recording at once ----------------------------------------------------------------------------- */
/* x: n samples. rate: bits per second to aim at (320 is what LowMesh uses; 0: the model's own fixed setting).
 * filter: 1 = noise filter on. -> bytes written to out (the message), -1: failed, too short, or `cap` too small.
 * info (4 values, may be NULL): codec packets, bytes of the radio packets without the lengths, radio packets,
 * microseconds it took */
EMBER_API int ember_encode(const int16_t *x, int n, float rate, int filter, uint8_t *out, int cap, int32_t *info);

/* ---- sending while the recording goes on ------------------------------------------------------------------- */
EMBER_API int ember_send_begin(float rate, int filter);     /* -> 1: started */
/* the next samples, any number -> bytes waiting in ember_send_take, -1: nothing is being sent */
EMBER_API int ember_send_feed(const int16_t *x, int n);
/* the recording is over -> codec packets in the whole message (0: too short), -1: nothing was being sent */
EMBER_API int ember_send_end(void);
EMBER_API void ember_send_drop(void);                       /* forget the message that is being sent */
/* whole radio packets made so far that were not taken yet, each with its length -> bytes written, `cap` at most */
EMBER_API int ember_send_take(uint8_t *out, int cap);

/* ---- receiving --------------------------------------------------------------------------------------------- */
/* -> samples the decoder gives at most for this message (size your buffer with it), 0: no radio packet of this
 * model in it */
EMBER_API int ember_samples(const uint8_t *message, int bytes);
/* message -> speech. The radio packets may be in any order; missing ones are bridged. -> samples written,
 * -1: failed. info (2 values, may be NULL): microseconds it took, codec packets that never came */
EMBER_API int ember_decode(const uint8_t *message, int bytes, int16_t *out, int cap, int32_t *info);
/* What one radio packet says about itself: the first codec packet in it (counted from the start of the message,
 * modulo 2048), how many it holds, whether the message ends with it. -> 1, or 0: damaged or of another model */
EMBER_API int ember_packet_info(const uint8_t *packet, int bytes, int *start, int *count, int *last);

#ifdef __cplusplus
}
#endif
#endif
