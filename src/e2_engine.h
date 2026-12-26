// Ember voice codec. Copyright (c) 2026 LowMesh LLC.
// SPDX-License-Identifier: CC-BY-NC-4.0
// Ember, a voice codec for very low bit rates: 16 kHz speech -> packets of 1 + words bytes, and the other way round.
// The arithmetic is 8-bit matrix products with floats between them, written so that every machine gives the same
// samples, bit for bit: a microcontroller, a phone, a PC. The weights come from the model file (.e2m).
//
// A message is decoded in pieces of 16 packets (0.64 s) while it is still coming in, be it over LoRa in radio packets of
// 4 s or over Wi-Fi in some of 0.2 s; it may last as long as it likes, the memory needed stays the same.
#pragma once
#include <stddef.h>
#include <stdint.h>

// What the engine calls: the program around it provides these (ember_api.cpp does, for a PC or a phone)
void *e2Alloc(size_t bytes);                       // 16-byte aligned, large
void e2Free(void *p);
int64_t e2Micros();
void e2Log(const char *fmt, ...);

// Engine (call all of it from one task but for e2Add; that task needs about 9 KB of stack)
// arena: memory the kernels work in, at least 64 KB, 16-byte aligned (64 is best). The result does not depend on
// its size, the speed a little. Nothing in it has to last: between two calls the app may use it for something else, as long
// as no noise filter is at work (a message that is being sent).
void e2Init(int8_t *arena, size_t arenaBytes);
// The model file (.e2m) has parts: what both directions need (1.2 MB), receiving (9.8 MB), sending with the noise
// filter (5.7 MB). The whole file lies in memory at a multiple of 16 and is used where it is, until e2Unload.
// what: the directions that are wanted; 0: all that is in the file. The parts that are used are checked against their sums.
enum { E2_RECEIVE = 1, E2_SEND = 2, E2_BOTH = 3 };
bool e2LoadAt(const uint8_t *file, size_t bytes, int what = 0);
void e2Unload();                                   // nothing of the model is used any more
int e2PacketBytes();                               // 1 + words, 0 without a model
bool e2CanReceive();
// Receiving a message: e2Open, then e2Add with each radio packet as it comes in (also from another task than the rest), and
// e2Next whenever there is room for more sound, until it returns 0; e2End. The packets may come in any order, some twice,
// some never, as long as none is more than 41 s early or late; those of other messages must be kept apart by the app.
bool e2Open(uint32_t seed = 1);
bool e2Add(const uint8_t *packet, int bytes);      // false: not one of this model, or no memory. The bytes are copied
enum { E2_PIECE = 10240, E2_MORE = -2 };           // most samples one e2Next gives; "more radio packets are needed first"
// -> samples written (about -1..1), 0 at the end, E2_MORE, -1 on error. A piece needs the packets up to 0.44 s behind it.
// now: the sound is about to run dry, so do not wait for radio packets that are missing in between: at most 0.64 s of
// quiet stands for what was lost (the sound before it falls away, that behind it rises)
int e2Next(float *out, bool now = false);
// If more was lost there: so many codec packets (40 ms each) are left out behind e2PauseAt samples of what e2Next just gave;
// 0: none. While somebody is still talking, silence of that length there keeps the player from running dry later on.
extern int e2Pause, e2PauseAt;
void e2Close();                                    // no more radio packets will come, although the last one has not
void e2End();
// Balance bytes: 6 more bytes in every radio packet say how the sender's sound was balanced between low and high; the
// receiver's equaliser brings its own sound there, while it decodes. Only with a model file that has them.
bool e2CanColour();
extern int e2Colour;                               // 0: the sender leaves them out, from the next e2SendBegin on
extern int e2Equal;                                // 0: the receiver does not use them, from the next e2Open on
extern int e2Lost;                                 // codec packets of this message that never came
// The same for a message whose codec packets (e2PacketBytes() each) are all there
bool e2Begin(const uint8_t *packets, int count, uint32_t seed = 1);
// Radio packets: the codec packets squeezed by an entropy coder, 3 bytes of header with them. Each one reads
// alone; what it was made with (model number) and where it belongs in the message is inside.
bool e2CanPack();
int e2ModelId();                                   // 1..14, 0 without a model
// What a radio packet says about itself: which codec packet of the message (40 ms each, modulo 2048) comes first in it, how
// many there are, whether the message ends with it. false: damaged or of another model
bool e2Header(const uint8_t *packet, int bytes, int *start, int *count, bool *last);
// One radio packet -> the codec packets inside, e2PacketBytes() each, for e2Begin. 0: damaged or of another model, or more
// than `most`. start: which codec packet of the message (40 ms each, modulo 2048) comes first; last: the message ends here
int e2Unpack(const uint8_t *packet, int bytes, uint8_t *out, int most, int *start = nullptr, bool *last = nullptr);
// Sender, with a model file that has it: works while the recording goes on. x: 16 kHz sound as the microphone gives it.
// ready: called from e2SendFeed and e2SendEnd with each radio packet when it is full, and with the last one.
typedef void (*E2Ready)(void *arg, const uint8_t *packet, int bytes, bool last);
bool e2CanSend();
// most: codec packets of 40 ms there will be at most, 0: no limit; room: bytes of a radio packet; per: codec packets in one
// at most; raw: if wanted, all codec packets before the squeezing.
// The fewer in one, the sooner it leaves and the less a lost one hurts, but each begins without knowing what was before.
bool e2SendBegin(int most, E2Ready ready, void *arg, int room = 240, int per = 255, uint8_t *raw = nullptr);
// What the sender pays for a bit: a higher price sends fewer bits per second. 0: the model file's own price; below 0:
// nothing changes. It counts from the next codec packet on, also in the middle of a recording, until another model is
// loaded. -> the price in use
float e2SendPrice(float price = -1);
// Bits per second to aim at instead of a fixed price (codec packets as packed; the radio packets' headers and balance
// bytes come on top). The price then moves from packet to packet, starting from the one in use; what a pause saves
// (3 s at most) goes to the speech after it. 0: fixed price again; below 0: nothing changes. Call it after e2SendPrice
// and before e2SendBegin. -> the aim in use
float e2SendRate(float rate = -1);
int e2SendFeed(const int16_t *x, int n);           // the next samples, any number -> codec packets done
int e2SendEnd();                                   // the rest -> codec packets in all (0: shorter than 3)
void e2SendDrop();                                 // forget it
int e2Encode(const int16_t *x, int n, E2Ready ready, void *arg, int room = 240, int per = 255, uint8_t *raw = nullptr);  // all of it at once
// The noise filter (if the model file has it) runs in front of the sender.
extern int e2Filter;                               // 0: off, from the next e2SendBegin on
bool e2CanFilter();
extern int64_t e2FilterUs;                         // time it took, for the last message
enum { E2S_FILTER, E2S_FRONT, E2S_PITCH, E2S_FEATS, E2S_NET, E2S_CHOICE, E2S_CATS };
extern const char *const e2SendName[E2S_CATS];
extern int64_t e2SendUs[E2S_CATS];                 // time per part of the last message (e2Us and e2Macs are set too)
extern int e2SentBytes, e2SentCuts;                // its radio packets: bytes in all, how many
bool e2CheckKernels();                             // for ports with their own vector kernels; always true in this build

enum { E2_UNPACK, E2_PRE, E2_HIDDEN, E2_BACK, E2_PROD, E2_VOICE, E2_SPEC, E2_OTHER, E2_CATS };
extern const char *const e2CatName[E2_CATS];
extern int64_t e2Us[E2_CATS];                      // time per part since e2Open or e2SendBegin
extern double e2Macs;                              // 8-bit multiplies since e2Open
// PC only: called with intermediate values (what, time step, values, count)
extern void (*e2Tap)(const char *what, int t, const float *v, int n);
