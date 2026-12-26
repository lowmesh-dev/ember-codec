// Ember voice codec. Copyright (c) 2026 LowMesh LLC.
// SPDX-License-Identifier: CC-BY-NC-4.0
//
// Command line tool: sound file -> Ember message -> sound file.
//
//   ember encode <in.wav> <out.ember>   [--rate 320] [--no-filter] [--room 240] [--per 75]
//   ember decode <in.ember> <out.wav>   [--drop 1,4]
//   ember try    <in.wav> <out.wav>     encode and decode in one go: what the other side would hear
//   ember info   <in.ember>             the radio packets of a message
//   ember plain  <in.wav> <out.wav>     the input as the encoder hears it (16 kHz, one channel), to compare by ear
//   all of them: [--model <file.e2m>]
//
// A .ember file is a message as ember.h describes it: radio packets one after another, each with its length
// (2 bytes, low byte first) in front of it.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ember.h"

typedef std::vector<uint8_t> Bytes;

static bool slurp(const std::string &path, Bytes &v) {
  FILE *f = fopen(path.c_str(), "rb");
  if (!f) return false;
  fseek(f, 0, SEEK_END); const long n = ftell(f); fseek(f, 0, SEEK_SET);
  v.resize(n > 0 ? (size_t)n : 0);
  const bool ok = v.empty() || fread(v.data(), 1, v.size(), f) == v.size();
  fclose(f);
  return ok;
}
static bool spit(const std::string &path, const void *d, size_t bytes) {
  FILE *f = fopen(path.c_str(), "wb");
  if (!f) return false;
  const bool ok = fwrite(d, 1, bytes, f) == bytes;
  return fclose(f) == 0 && ok;
}
static uint32_t le(const uint8_t *p, int n) { uint32_t v = 0; for (int i = n; i--;) v = v << 8 | p[i]; return v; }

// ---------------------------------------------------------------- sound files
// A WAV file (8 to 32-bit integers or 32-bit floats, any number of channels) -> one channel of floats and its rate
static bool readWav(const std::string &path, std::vector<float> &x, int &rate) {
  Bytes b;
  if (!slurp(path, b)) { fprintf(stderr, "cannot read %s\n", path.c_str()); return false; }
  if (b.size() < 12 || memcmp(b.data(), "RIFF", 4) || memcmp(b.data() + 8, "WAVE", 4)) { fprintf(stderr, "%s is not a WAV file\n", path.c_str()); return false; }
  int fmt = 0, ch = 0, bits = 0; rate = 0;
  const uint8_t *data = nullptr; size_t bytes = 0;
  for (size_t at = 12; at + 8 <= b.size();) {
    const uint32_t n = le(&b[at + 4], 4);
    const uint8_t *p = &b[at + 8];
    const size_t have = b.size() - at - 8 < n ? b.size() - at - 8 : n;
    if (!memcmp(&b[at], "fmt ", 4) && have >= 16) {
      fmt = (int)le(p, 2); ch = (int)le(p + 2, 2); rate = (int)le(p + 4, 4); bits = (int)le(p + 14, 2);
      if (fmt == 0xfffe && have >= 26) fmt = (int)le(p + 24, 2);      // "extensible": the real kind is further down
    } else if (!memcmp(&b[at], "data", 4)) { data = p; bytes = have; }
    at += 8 + (size_t)n + (n & 1);
  }
  const bool whole = fmt == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32), real = fmt == 3 && bits == 32;
  if (!data || ch < 1 || rate < 4000 || !(whole || real)) { fprintf(stderr, "%s: a kind of WAV this tool does not read (plain PCM or 32-bit float is fine)\n", path.c_str()); return false; }
  const int each = bits / 8;
  const size_t n = bytes / ((size_t)each * ch);
  x.resize(n);
  for (size_t i = 0; i < n; ++i) {
    double sum = 0;
    for (int c = 0; c < ch; ++c) {
      const uint8_t *p = data + (i * ch + c) * each;
      if (real) { float v; memcpy(&v, p, 4); sum += v; }
      else if (bits == 8) sum += (p[0] - 128) / 128.0;
      else if (bits == 16) sum += (int16_t)le(p, 2) / 32768.0;
      else if (bits == 24) sum += (int32_t)(le(p, 3) << 8) / 2147483648.0;
      else sum += (int32_t)le(p, 4) / 2147483648.0;
    }
    x[i] = (float)(sum / ch);
  }
  return true;
}
// To 16 kHz: every output sample is a weighted sum of the input around its place (a windowed sinc below both
// rates' limits), so nothing above 8 kHz folds back
static std::vector<float> to16k(const std::vector<float> &x, int rate) {
  if (rate == 16000) return x;
  const double pi = 3.14159265358979323846, step = rate / 16000.0;
  const double fc = 0.46 * (step > 1 ? 1 / step : 1);                 // cut-off, in cycles per input sample
  const int half = (int)ceil(16 / fc);                               // 32 zero crossings to each side
  const long n = (long)floor(x.size() / step);
  std::vector<float> y((size_t)(n > 0 ? n : 0));
  for (long i = 0; i < n; ++i) {
    const double t = i * step;
    const long mid = (long)floor(t);
    double sum = 0, weights = 0;
    for (long k = mid - half + 1; k <= mid + half; ++k) {
      const double d = t - k, u = d / half;
      if (u <= -1 || u >= 1) continue;
      const double a = 2 * pi * fc * d;
      const double w = (d == 0 ? 1 : sin(a) / a) * (0.42 + 0.5 * cos(pi * u) + 0.08 * cos(2 * pi * u));
      weights += w;
      if (k >= 0 && k < (long)x.size()) sum += w * x[(size_t)k];
    }
    y[(size_t)i] = (float)(sum / weights);
  }
  return y;
}
static std::vector<int16_t> to16bit(const std::vector<float> &x) {
  std::vector<int16_t> y(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    const double v = floor(x[i] * 32768.0 + 0.5);
    y[i] = (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
  }
  return y;
}
static bool writeWav(const std::string &path, const int16_t *x, size_t n) {
  Bytes b(44 + 2 * n);
  auto put = [&](size_t at, uint32_t v, int k) { for (int i = 0; i < k; ++i) b[at + i] = (uint8_t)(v >> (8 * i)); };
  memcpy(&b[0], "RIFF", 4); put(4, (uint32_t)(36 + 2 * n), 4); memcpy(&b[8], "WAVEfmt ", 8);
  put(16, 16, 4); put(20, 1, 2); put(22, 1, 2); put(24, 16000, 4); put(28, 32000, 4); put(32, 2, 2); put(34, 16, 2);
  memcpy(&b[36], "data", 4); put(40, (uint32_t)(2 * n), 4);
  for (size_t i = 0; i < n; ++i) put(44 + 2 * i, (uint16_t)x[i], 2);
  if (!spit(path, b.data(), b.size())) { fprintf(stderr, "cannot write %s\n", path.c_str()); return false; }
  return true;
}

// ---------------------------------------------------------------- the model
static bool loadModel(std::string path, const char *self) {
  std::vector<std::string> tries;
  if (!path.empty()) tries.push_back(path);
  else {
    if (const char *e = getenv("EMBER_MODEL")) tries.push_back(e);
    std::string dir = self ? self : "";
    const size_t cut = dir.find_last_of("/\\");
    dir = cut == std::string::npos ? "." : dir.substr(0, cut);
    for (const char *rel : {"ember.e2m", "model/ember.e2m"}) tries.push_back(rel);
    for (const char *rel : {"/ember.e2m", "/model/ember.e2m", "/../model/ember.e2m", "/../../model/ember.e2m"}) tries.push_back(dir + rel);
  }
  for (const std::string &p : tries) {
    Bytes m;
    if (!slurp(p, m) || m.empty()) {
      if (!path.empty()) { fprintf(stderr, "cannot read the model file %s\n", p.c_str()); return false; }
      continue;
    }
    uint8_t *room = ember_model_room((int)m.size());
    if (!room) break;
    memcpy(room, m.data(), m.size());
    if (ember_model_ready((int)m.size())) return true;
    fprintf(stderr, "%s is damaged or not an Ember model file\n", p.c_str());
    return false;
  }
  fprintf(stderr, "no model file found; give one with --model <file.e2m> (it is in the folder model/)\n");
  return false;
}

// ---------------------------------------------------------------- the commands
struct Opts { std::string model, drop; float rate = 320; int filter = 1, room = 240, per = 75; };

static bool encode(const Opts &o, const std::string &in, Bytes &msg, double &secs) {
  std::vector<float> f; int rate = 0;
  if (!readWav(in, f, rate)) return false;
  const std::vector<int16_t> x = to16bit(to16k(f, rate));
  if (rate != 16000) fprintf(stderr, "%s: %d Hz brought to 16000 Hz\n", in.c_str(), rate);
  if (!ember_packets(o.room, o.per)) { fprintf(stderr, "--room must be 32 to 2048 and --per 1 to 255\n"); return false; }
  msg.resize((x.size() / 640 + 16) * 24 + 4096);
  int32_t info[4] = {0, 0, 0, 0};
  const int n = ember_encode(x.data(), (int)x.size(), o.rate, o.filter, msg.data(), (int)msg.size(), info);
  if (n < 0) { fprintf(stderr, "could not encode %s (at least 0.12 s of sound is needed)\n", in.c_str()); return false; }
  msg.resize((size_t)n);
  secs = info[0] * 0.04;
  printf("encoded  %.2f s of speech -> %d bytes in %d radio packet%s = %.0f bits/s  (%.0f ms, %.0f times faster than live)\n",
         secs, info[1], info[2], info[2] == 1 ? "" : "s", 8.0 * info[1] / secs, info[3] / 1e3, secs / (info[3] / 1e6 + 1e-9));
  return true;
}
static bool decode(const Opts &o, Bytes msg, const std::string &out) {
  if (!o.drop.empty()) {                               // leave out some radio packets, as a radio would
    std::vector<int> gone;
    for (const char *p = o.drop.c_str(); *p;) { gone.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; }
    Bytes kept; int k = 0, dropped = 0;
    for (size_t i = 0; i + 2 <= msg.size(); ++k) {
      const size_t n = 2 + (size_t)(msg[i] | msg[i + 1] << 8);
      if (i + n > msg.size()) break;
      bool lose = false;
      for (int g : gone) lose |= g == k;
      if (lose) ++dropped; else kept.insert(kept.end(), msg.begin() + (long)i, msg.begin() + (long)(i + n));
      i += n;
    }
    printf("dropped  %d of %d radio packets\n", dropped, k);
    msg.swap(kept);
  }
  const int most = ember_samples(msg.data(), (int)msg.size());
  if (!most) { fprintf(stderr, "no Ember radio packet of this model in the message\n"); return false; }
  std::vector<int16_t> y((size_t)most);
  int32_t info[2] = {0, 0};
  const int n = ember_decode(msg.data(), (int)msg.size(), y.data(), most, info);
  if (n < 0) { fprintf(stderr, "could not decode the message\n"); return false; }
  const double secs = n / 16000.0;
  printf("decoded  %.2f s of speech", secs);
  if (info[1]) printf(", %d of its 40 ms packets never came (holes are bridged, long ones shortened to 0.64 s)", info[1]);
  printf("  (%.0f ms, %.0f times faster than live)\n", info[0] / 1e3, secs / (info[0] / 1e6 + 1e-9));
  return writeWav(out, y.data(), (size_t)n);
}
static bool info(const Bytes &msg) {
  int k = 0, total = 0, packets = 0;
  for (size_t i = 0; i + 2 <= msg.size(); ++k) {
    const int n = msg[i] | msg[i + 1] << 8;
    if (i + 2 + (size_t)n > msg.size()) { printf("the file ends in the middle of radio packet %d\n", k); break; }
    int start = 0, count = 0, last = 0;
    if (ember_packet_info(&msg[i + 2], n, &start, &count, &last))
      printf("radio packet %2d: %3d bytes, speech from %6.2f s on, %5.2f s long%s\n", k, n, start * 0.04, count * 0.04, last ? ", the last one" : "");
    else printf("radio packet %2d: %3d bytes, damaged or made with another model\n", k, n);
    total += n; packets += count; i += 2 + (size_t)n;
  }
  if (packets) printf("in all: %d bytes for %.2f s = %.0f bits/s\n", total, packets * 0.04, 8.0 * total / (packets * 0.04));
  return k > 0;
}

static int usage() {
  fprintf(stderr,
    "Ember voice codec\n"
    "  ember encode <in.wav> <out.ember>   [--rate 320] [--no-filter] [--room 240] [--per 75]\n"
    "  ember decode <in.ember> <out.wav>   [--drop 1,4]\n"
    "  ember try    <in.wav> <out.wav>     encode and decode in one go: what the other side would hear\n"
    "  ember info   <in.ember>\n"
    "  ember plain  <in.wav> <out.wav>     the input as the encoder hears it (16 kHz, one channel), to compare by ear\n"
    "options\n"
    "  --model <file>   the model file (default: model/ember.e2m, or what EMBER_MODEL names)\n"
    "  --rate <n>       bits per second to aim at, 0 = the model's own fixed setting (default 320)\n"
    "  --no-filter      without the noise filter in front of the encoder\n"
    "  --room <n>       bytes in one radio packet at most (default 240)\n"
    "  --per <n>        40 ms packets in one radio packet at most (default 75 = 3 s)\n"
    "  --drop <i,j,..>  leave these radio packets out before decoding (0 is the first)\n");
  return 1;
}

int main(int argc, char **argv) {
  Opts o;
  std::vector<std::string> words;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char * { if (i + 1 >= argc) { usage(); exit(1); } return argv[++i]; };
    if (a == "--model") o.model = next();
    else if (a == "--rate") o.rate = (float)atof(next());
    else if (a == "--room") o.room = atoi(next());
    else if (a == "--per") o.per = atoi(next());
    else if (a == "--drop") o.drop = next();
    else if (a == "--no-filter") o.filter = 0;
    else if (a.rfind("--", 0) == 0) return usage();
    else words.push_back(a);
  }
  if (words.empty()) return usage();
  const std::string cmd = words[0];
  const size_t need = cmd == "info" ? 2 : 3;
  if ((cmd != "encode" && cmd != "decode" && cmd != "try" && cmd != "info" && cmd != "plain") || words.size() != need) return usage();
  if (cmd == "plain") {
    std::vector<float> f; int rate = 0;
    if (!readWav(words[1], f, rate)) return 3;
    const std::vector<int16_t> x = to16bit(to16k(f, rate));
    if (!writeWav(words[2], x.data(), x.size())) return 3;
    printf("wrote   %5.2f s at 16 kHz, one channel\n", (double)x.size() / 16000.0);
    return 0;
  }
  if (!loadModel(o.model, argv[0])) return 2;
  Bytes msg; double secs = 0;
  if (cmd == "encode") return encode(o, words[1], msg, secs) && (spit(words[2], msg.data(), msg.size()) || (fprintf(stderr, "cannot write %s\n", words[2].c_str()), false)) ? 0 : 3;
  if (cmd == "try") return encode(o, words[1], msg, secs) && decode(o, msg, words[2]) ? 0 : 3;
  if (!slurp(words[1], msg)) { fprintf(stderr, "cannot read %s\n", words[1].c_str()); return 3; }
  if (cmd == "decode") return decode(o, msg, words[2]) ? 0 : 3;
  return info(msg) ? 0 : 3;
}
