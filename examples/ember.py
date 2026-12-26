# Ember voice codec. Copyright (c) 2026 LowMesh LLC.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Ember from Python, through the shared library (build it with -DEMBER_SHARED=ON).

    python examples/ember.py samples/speech.wav out.wav

encodes the file, says how many bytes that took, and writes what a receiver would hear.
Only the Python standard library is used; the sound file must be 16-bit, one channel, 16 kHz
(the command line tool `ember` reads other kinds too).
"""
import ctypes
import os
import sys
import wave

_HERE = os.path.dirname(os.path.abspath(__file__))


def _find(names, folders):
    for folder in folders:
        for name in names:
            path = os.path.join(folder, name)
            if os.path.exists(path):
                return path
    raise FileNotFoundError("%s not found in %s" % (" / ".join(names), ", ".join(folders)))


class Ember:
    def __init__(self, library=None, model=None):
        root = os.path.dirname(_HERE)
        library = library or _find(["libember.dll", "ember.dll", "libember.so", "libember.dylib"],
                                   [os.path.join(root, "build"), root, _HERE])
        model = model or os.environ.get("EMBER_MODEL") or os.path.join(root, "model", "ember.e2m")
        self.lib = lib = ctypes.CDLL(library)
        lib.ember_model_room.restype = ctypes.c_void_p
        lib.ember_model_room.argtypes = [ctypes.c_int]
        lib.ember_model_ready.argtypes = [ctypes.c_int]
        lib.ember_packets.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.ember_encode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int,
                                     ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.ember_samples.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.ember_decode.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        with open(model, "rb") as f:
            data = f.read()
        room = lib.ember_model_room(len(data))
        if not room:
            raise RuntimeError("no memory for the model")
        ctypes.memmove(room, data, len(data))
        if not lib.ember_model_ready(len(data)):
            raise RuntimeError("%s is not an Ember model file" % model)

    def encode(self, pcm, rate=320.0, noise_filter=True, room=240, per=75):
        """pcm: bytes of 16-bit samples at 16 kHz -> (the message as bytes, facts about it)"""
        n = len(pcm) // 2
        if not self.lib.ember_packets(room, per):
            raise ValueError("room must be 32..2048 and per 1..255")
        cap = (n // 640 + 16) * 24 + 4096
        out = ctypes.create_string_buffer(cap)
        info = (ctypes.c_int32 * 4)()
        src = ctypes.create_string_buffer(bytes(pcm), 2 * n)
        got = self.lib.ember_encode(src, n, rate, 1 if noise_filter else 0, out, cap, info)
        if got < 0:
            raise RuntimeError("could not encode (at least 0.12 s of sound is needed)")
        return out.raw[:got], {"seconds": info[0] * 0.04, "bytes": info[1], "radio_packets": info[2],
                               "bits_per_second": 8.0 * info[1] / (info[0] * 0.04), "milliseconds": info[3] / 1000.0}

    def decode(self, message):
        """the message -> bytes of 16-bit samples at 16 kHz"""
        most = self.lib.ember_samples(message, len(message))
        if not most:
            raise RuntimeError("no Ember radio packet of this model in the message")
        out = ctypes.create_string_buffer(2 * most)
        got = self.lib.ember_decode(message, len(message), out, most, None)
        if got < 0:
            raise RuntimeError("could not decode the message")
        return out.raw[:2 * got]


def packets(message):
    """the radio packets of a message, each one ready to go out on its own"""
    at, found = 0, []
    while at + 2 <= len(message):
        n = message[at] | message[at + 1] << 8
        if at + 2 + n > len(message):
            break
        found.append(message[at + 2:at + 2 + n])
        at += 2 + n
    return found


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with wave.open(sys.argv[1], "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
            sys.exit("this example wants 16-bit, one channel, 16 kHz; `ember plain in.wav out.wav` makes that")
        pcm = w.readframes(w.getnframes())
    ember = Ember()
    message, facts = ember.encode(pcm)
    print("%.2f s of speech -> %d bytes in %d radio packets = %.0f bits/s" %
          (facts["seconds"], facts["bytes"], facts["radio_packets"], facts["bits_per_second"]))
    for k, p in enumerate(packets(message)):
        print("  radio packet %d: %d bytes" % (k, len(p)))
    sound = ember.decode(message)
    with wave.open(sys.argv[2], "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(sound)
    print("wrote %s (%.2f s)" % (sys.argv[2], len(sound) / 32000.0))
