# Ember

Ember is a voice codec for radios where every byte counts. It turns speech into about **330 bits per second**
and back into 16 kHz sound. About six seconds of speech fit into one LoRa packet.

It is made by [LowMesh](https://lowmesh.com) for voice messages and push-to-talk over LoRa mesh networks.

This repository holds the codec engine, a trained model, a command line tool and a description of the packet
format. It is **free for non-commercial use**: see [Licence](#licence).

## What it does

| | |
|---|---|
| Bit rate | 300 to 360 bits/s, depending on the recording, radio packet headers included. The sender aims at a rate you choose (default: 320 bits/s before the headers). |
| Sound | 16 kHz, one channel, in and out |
| Packet | 40 ms of speech per codec packet; up to 3 s of them go into one radio packet of at most 240 bytes |
| Loss | Every radio packet decodes alone. A message plays also when some packets never came: short holes are bridged, long ones shortened. |
| Noise | A noise filter runs in front of the encoder (can be switched off) |
| Same result everywhere | The engine is written so that every processor gives the same bytes and the same samples, bit for bit. A test that comes with it checks your build. |
| Speed | On a fast desktop PC about 20 times faster than live for encoding and 15 times for decoding, on one core |
| Model | One file of 16 MB: 1.2 MB shared, 9.8 MB for receiving, 5.7 MB for sending |

For scale: the sample in `samples/` is 5.84 s long. Ember codes it into **248 bytes** (340 bits/s). Codec 2 at its lowest
rate (700 bits/s) needs 511 bytes for the same time, and at 3200 bits/s it needs 2,336 bytes. With
`--room 255 --per 255` the whole sample goes into a single radio packet of 245 bytes.

Listen first, then decide: [`samples/speech.wav`](samples/speech.wav) is the original,
[`samples/speech_ember.wav`](samples/speech_ember.wav) is what comes out of those 248 bytes.

## What it is not good at

- **Deep voices** lose some of their character.
- **Strong accents** are harder to understand.
- **It learned from audiobooks**: about 70 hours of English and about 19 hours of chapters in a dozen or more
  languages. Careful readers and good microphones are what it knows best. Everyday recordings from a phone, and
  languages other than English, come through less clearly.
- **Speech only.** Music and other sounds come out wrong.
- **Not for telephone-style talking.** Encoder and decoder work in steps of 0.64 s and look a little ahead, so the
  sound arrives with a delay of more than a second. That suits voice messages and push-to-talk.
- **A damaged radio packet is lost as a whole.** The bytes are packed tightly, so one wrong bit spoils the rest of
  that radio packet. Send them with a checksum and drop the bad ones; the decoder bridges the hole.

## Try it

You need CMake (3.20 or newer) and GCC or Clang. The Microsoft compiler does not build it; on Windows use
MinGW-w64 and add `-G Ninja` or `-G "MinGW Makefiles"` to the first line.

```
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build
```

The last line checks that your build gives exactly the bytes and samples of the reference build.

```
build/ember try    samples/speech.wav heard.wav       what the other side would hear
build/ember encode samples/speech.wav message.ember   speech -> bytes
build/ember info   message.ember                      the radio packets of a message
build/ember decode message.ember heard.wav            bytes -> speech
build/ember decode message.ember heard.wav --drop 1   the same with the second radio packet lost
build/ember plain  recording.wav plain.wav            any WAV as the encoder hears it (16 kHz, one channel)
```

Input files may be WAV at any sample rate, with one or more channels; the tool brings them to 16 kHz, one channel.

Settings of the encoder:

| Option | Meaning |
|---|---|
| `--rate 320` | Bits per second to aim at. Lower is smaller and rougher. `0` uses the model's own fixed setting. |
| `--no-filter` | Without the noise filter |
| `--room 240` | Most bytes in one radio packet (32 to 2048; a LoRa packet holds 255, a LoRaWAN packet often less) |
| `--per 75` | Most 40 ms packets in one radio packet (75 = 3 s). Fewer: each one leaves sooner and a lost one hurts less, but every radio packet costs 3 bytes of header and starts without knowing what was said before. |

On the sample: 3 s per radio packet gives 340 bits/s, 1 s gives 359, 0.2 s gives 488.

## Use it in your own program

[`src/ember.h`](src/ember.h) is a small C interface: load the model, `ember_encode` and `ember_decode` for a whole
recording, and `ember_send_begin` / `ember_send_feed` / `ember_send_take` / `ember_send_end` for sending while the
recording still runs. Build with `-DEMBER_SHARED=ON` for a shared library;
[`examples/ember.py`](examples/ember.py) uses it from Python with nothing but the standard library.

The engine itself ([`src/e2_engine.h`](src/e2_engine.h)) can also receive a message while it is still coming in and
plays it in pieces. It was first written for the microcontroller in the LowMesh Spark and needs
little working memory beyond the model. This repository holds the portable C++ version, which is not tuned for
any one processor.

Two rules when you build it in another way than with the CMake file here: compile with `-ffp-contract=off`, and
never with `-ffast-math`. Otherwise your sender and other people's receivers stop agreeing on the bytes. Run the
test (`tests/same_bytes.cmake`) on every new kind of machine.

## The format

[`docs/FORMAT.md`](docs/FORMAT.md) describes the radio packets, the codec packets inside them and the model file.

## Contributing

Bug reports are welcome as issues, and so are test results from other machines (does `ctest` pass?).

Please do not send code changes for now. LowMesh uses this code in its own products, and a change that comes
under the non-commercial licence could not go into them. An agreement for contributors will follow.

## Licence

Ember is **patent pending**.

The code, the model and the documents in this repository are licensed under
[Creative Commons Attribution-NonCommercial 4.0 International](LICENSE) (CC BY-NC 4.0),
copyright (c) 2026 LowMesh LLC. In plain words, and without replacing the licence text:

- You may use, copy, change and share them for **non-commercial** purposes: hobby projects, amateur radio,
  research, teaching, trying it out.
- You must say where it comes from (LowMesh Ember) and that it is under this licence.
- You may **not** sell it or build it into a product or service you earn money with.
- The licence covers copyright. It gives no rights to patents or trademarks.

For commercial use, ask LowMesh for a licence: **[sales@lowmesh.com](mailto:sales@lowmesh.com)**.

Parts that come from others, and the data the model learned from, are listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
