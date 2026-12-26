# The Ember format

This page describes what Ember puts on the air and what is in the model file. The source code in `src/` is the
exact definition: where this page and the code differ, the code is right.

All numbers of more than one byte are stored low byte first.

## 1. Sound

16 kHz, one channel. The encoder takes 16-bit samples; the decoder gives the same.

Speech is cut into **codec packets** of 40 ms (640 samples). A message is a row of codec packets, counted from 0.

## 2. A message

A message is a row of **radio packets**. Each radio packet holds a run of codec packets and reads alone: it
needs no other radio packet to be decoded, and it says where in the message its codec packets belong. So the
radio packets of a message may arrive in any order, twice, or not at all.

A radio packet carries no length and no checksum of its own. The link below it has to deliver it whole or not at
all (a LoRa packet with its CRC does). When a message is stored in a file or sent through a pipe, each radio
packet has its length in front of it, as 2 bytes. This is the `.ember` file of the command line tool and the
form the functions in `ember.h` use.

```
.ember file:   [length, 2 bytes] [radio packet] [length, 2 bytes] [radio packet] ...
```

## 3. A radio packet

```
byte 0     bits 7..4   model number (1..14)
           bit  3      1: the message ends with this radio packet
           bits 2..0   the 3 highest bits of `start`
byte 1                 the 8 lowest bits of `start`
byte 2                 `count`: how many codec packets are inside (1..255)
bytes 3..              the codec packets, squeezed by the entropy coder (section 5)
```

- `start` is the number of the first codec packet in this radio packet, counted from the start of the message,
  modulo 2048 (2048 codec packets are 81.92 s). A receiver places a radio packet at the position closest to what
  it has already received, so messages may be longer than that as long as no radio packet is more than about
  41 s early or late.
- `count` codec packets follow each other without gaps: 40 ms each.
- The model number says which model made the packet. A receiver with another model refuses it. The model in this
  repository has the number 2.

A model file may also define a second model number for radio packets that carry 6 **balance bytes** between the
header and the coded bytes (12 frequency bands, 4 bits each: how loud each band of the sender's sound was). The
model in this repository does not use them.

The sender closes a radio packet when it has reached the most bytes or the most codec packets it was told
(240 bytes and 75 codec packets unless set otherwise), or when the message ends.

## 4. A codec packet

Before the entropy coder a codec packet is `1 + words` bytes. With the model in this repository `words` is 5, so
a codec packet is 6 bytes for 40 ms: 1200 bits/s before the entropy coder, about 330 after it.

```
byte 0        pitch
bytes 1..5    one byte per word
```

- **Pitch.** One value for the 40 ms. The model file holds two numbers `a`, `b` (array `pitch.line`), and
  `a + b * value` is log2(pitch / 180 Hz). Between the middles of two codec packets the decoder moves along a
  straight line. The sender only uses every `step`-th value (`step` comes with the model file), so the byte has
  fewer than 256 possible values.
- **Words.** Each of the 5 bytes picks one of 256 entries from its own table; an entry is 8 numbers (array
  `words` of the model file: 5 x 256 x 8 values). Together the 40 numbers say what the speech sounds like in
  these 40 ms. The decoder's networks turn them, with the pitch, into sound.

Which words the sender picks is its own business: any row of bytes decodes to something. The sender in this
repository picks, byte after byte, words that are close to what its network heard and that the entropy coder
expects, so that they cost few bits; how much a bit may cost is the `price`, and a rate target moves the price
from packet to packet.

## 5. The entropy coder

The codec packets of a radio packet are written with a range coder. For every byte, a small network (the
"guesser") gives the odds of each possible value from the bytes before it in the same radio packet; likely
values cost few bits.

- The guesser starts fresh in every radio packet. That is why a radio packet reads alone, and why short radio
  packets cost more bits per second: the first codec packets in each are coded without knowing what came before.
- Sender and receiver must come to exactly the same odds. The guesser therefore works with whole numbers only
  (8-bit weights, 32-bit sums, tables from the model file, shifts): no floating point is involved. See
  `oddsPacket`, `oddsCounts`, `oddsTell` in `src/e2_odds.inl`.
- For each byte the guesser gives counts for all possible values. They add up to 65536 and none is 0.
- The range coder (`Coder` and `Decoder` in `src/e2_odds.inl`) has a 32-bit range, renormalises a byte at a
  time while the range is below 2^24, and carries into bytes already written. Its first output byte is always
  0 and is not sent. At the end the sender writes the shortest ending that still falls into the last range and
  drops zero bytes at the very end; the reader takes zeros for whatever is missing behind the last byte.

One wrong bit in a radio packet makes everything behind it in that radio packet meaningless. Radio packets with
a failed checksum must be dropped, not decoded.

## 6. What the receiver does with missing packets

Codec packets that never came leave a hole. The decoder fills a hole in the middle of a message with made-up
codec packets, up to 16 of them (0.64 s): their pitch and words lie on a straight line between the last packet
before the hole and the first one after it, and the sound falls away within 0.12 s behind the last real packet
and rises again in front of the next one. So a hole is heard as a short pause, not as a click.

If the hole is longer than 0.64 s, the rest of the time is left out; the engine tells the program how much
(`e2Pause`, `e2PauseAt`), so that a player can put silence there if it wants to keep the timing. A missing start
or a missing end of a message is not made up: the sound begins with the first packet that came and ends with the
last one, with a short fade.

## 7. Timing

- The sender works in steps of 16 codec packets (0.64 s) and needs to hear about 1 s from the start of each
  step before it can code it.
- The receiver gives sound in pieces of 16 codec packets (10240 samples) and needs the codec packets up to
  0.44 s behind a piece before it can play it.
- The sender's bytes do not depend on how the samples are fed to it (all at once or a few at a time). The
  size of the radio packets does change the bytes: the sender chooses its words with the entropy coder in mind.

## 8. The model file (`.e2m`)

One file holds what both directions need. It starts with a head, a list of its parts and a list of all arrays;
the parts follow, each at a multiple of 512 bytes, so that a device can load only the parts it needs.

```
Head    "E2M2", number of arrays, number of parts, bytes of head and lists, two checksums, a stamp, 0     (32 bytes)
Part    name (12 bytes), what it is for (1 receive, 2 send, 3 both), where, bytes, two checksums          (32 bytes each)
Entry   name (24 bytes), type, number of values, where                                                     (36 bytes each)
```

The model in this repository has four parts:

| Part | Needed for | Size |
|---|---|---|
| `both` | sending and receiving, such as the word tables and the guesser | 1.2 MB |
| `receive` | receiving: the networks that make sound | 9.8 MB |
| `send` | sending, such as the encoder network and the pitch tracker | 5.6 MB |
| `filter` | sending: the noise filter | 0.1 MB |

Each part and the lists carry a sum over their 32-bit words (`sumUp`). `File` and `e2LoadAt` in
`src/e2_engine.cpp` read the file and check the sums.

## 9. Same numbers on every machine

Sender and receiver only understand each other if both compute the same numbers, and the decoder's sound is the
same on every machine for the same bytes. The engine therefore does its matrix products in 8-bit whole numbers
and writes out every floating-point step that could differ between processors (rounding to nearest even,
multiply-add in one step only where the code says so, its own `exp`, `log2`, `sin`, `cos`, `tanh`). It has to be
compiled with `-ffp-contract=off` and without `-ffast-math`. `ctest` checks a build against the reference.
