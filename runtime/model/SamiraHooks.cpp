#include "model/SamiraHooks.hpp"

#include "AwakeClock.hpp"
#include "StderrLine.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

namespace splash::model {
namespace {

constexpr char kInteroMagic[4] = {'S', 'M', 'I', 'N'};
constexpr char kPersonaMagic[4] = {'S', 'M', 'P', 'R'};
constexpr double kScalePollIntervalMs = 2000.0;

float clampScale(float v) noexcept {
  if (!std::isfinite(v)) return 0.0f;
  return std::clamp(v, 0.0f, 1.5f);
}

std::string_view trimWhitespace(std::string_view s) noexcept {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return s;
}

bool isValidJsonNumberSyntax(std::string_view s) noexcept {
  if (s.empty() || s.size() > 64) return false;
  // Strict JSON number grammar: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
  size_t i = 0;
  if (s[i] == '-') {
    ++i;
    if (i == s.size()) return false;
  }
  if (s[i] == '0') {
    ++i;
  } else if (s[i] >= '1' && s[i] <= '9') {
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
  } else {
    return false;
  }
  if (i < s.size() && s[i] == '.') {
    ++i;
    if (i == s.size() || s[i] < '0' || s[i] > '9') return false;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
  }
  if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
    if (i == s.size() || s[i] < '0' || s[i] > '9') return false;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
  }
  return i == s.size();
}

std::optional<float> parseNumberToken(std::string_view s) noexcept {
  s = trimWhitespace(s);
  if (!isValidJsonNumberSyntax(s)) return std::nullopt;
  float val = 0.0f;
  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val, std::chars_format::general);
  if (ec != std::errc{} || ptr != s.data() + s.size() || !std::isfinite(val)) return std::nullopt;
  return val;
}

bool skipJsonWs(std::string_view text, size_t &pos) noexcept {
  while (pos < text.size() &&
         (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\r' || text[pos] == '\n')) {
    ++pos;
  }
  return pos < text.size();
}

// Consumes a JSON string starting at text[pos] == '"', advancing pos past the closing '"'.
bool consumeJsonString(std::string_view text, size_t &pos, std::string_view &rawContent) noexcept {
  if (pos >= text.size() || text[pos] != '"') return false;
  const size_t start = ++pos;
  while (pos < text.size()) {
    const char c = text[pos++];
    if (c == '\\') {
      if (pos >= text.size()) return false;
      ++pos;
      continue;
    }
    if (c == '"') {
      rawContent = text.substr(start, pos - 1 - start);
      return true;
    }
    if (static_cast<unsigned char>(c) < 0x20u) return false;
  }
  return false;
}

// Consumes any syntactically valid JSON value (up to maxDepth) and sets span to its slice.
bool consumeJsonValue(std::string_view text, size_t &pos, std::string_view &valSpan, int depth = 0) noexcept {
  if (depth > 16 || !skipJsonWs(text, pos)) return false;
  const size_t start = pos;
  const char c = text[pos];
  if (c == '"') {
    std::string_view unused;
    if (!consumeJsonString(text, pos, unused)) return false;
    valSpan = text.substr(start, pos - start);
    return true;
  }
  if (c == '{' || c == '[') {
    const char close = (c == '{') ? '}' : ']';
    ++pos;
    if (!skipJsonWs(text, pos)) return false;
    if (text[pos] == close) {
      ++pos;
      valSpan = text.substr(start, pos - start);
      return true;
    }
    while (true) {
      if (c == '{') {
        std::string_view k;
        if (!consumeJsonString(text, pos, k)) return false;
        if (!skipJsonWs(text, pos) || text[pos] != ':') return false;
        ++pos;
      }
      std::string_view elem;
      if (!consumeJsonValue(text, pos, elem, depth + 1)) return false;
      if (!skipJsonWs(text, pos)) return false;
      if (text[pos] == close) {
        ++pos;
        valSpan = text.substr(start, pos - start);
        return true;
      }
      if (text[pos] != ',') return false;
      ++pos;
      if (!skipJsonWs(text, pos)) return false;
    }
  }
  if (text.substr(pos).starts_with("true")) {
    pos += 4;
    valSpan = text.substr(start, 4);
    return true;
  }
  if (text.substr(pos).starts_with("false")) {
    pos += 5;
    valSpan = text.substr(start, 5);
    return true;
  }
  if (text.substr(pos).starts_with("null")) {
    pos += 4;
    valSpan = text.substr(start, 4);
    return true;
  }
  // Must be a JSON number.
  while (pos < text.size() && text[pos] != ',' && text[pos] != '}' && text[pos] != ']' && text[pos] != ' ' &&
         text[pos] != '\t' && text[pos] != '\r' && text[pos] != '\n') {
    ++pos;
  }
  valSpan = text.substr(start, pos - start);
  return isValidJsonNumberSyntax(valSpan);
}

template <typename T> bool readExact(std::ifstream &in, T &value) {
  in.read(reinterpret_cast<char *>(&value), static_cast<std::streamsize>(sizeof(T)));
  return static_cast<bool>(in);
}

bool readFloats(std::ifstream &in, std::vector<float> &out, size_t count) {
  out.resize(count);
  in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(count * sizeof(float)));
  if (!in) return false;
  for (float v : out) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}

bool isValidBasisVersion(const std::string &s) noexcept {
  if (s.empty() || s.size() > 64) return false;
  for (unsigned char c : s) {
    if (c < 0x20u || c > 0x7Eu) return false;
  }
  return true;
}

std::string escapeJsonString(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (unsigned char c : s) {
    if (c == '"') out.append("\\\"");
    else if (c == '\\') out.append("\\\\");
    else out.push_back(static_cast<char>(c));
  }
  out.push_back('"');
  return out;
}

void appendFixedFloat(std::string &out, double v, int precision) {
  if (!std::isfinite(v)) {
    out.append("0");
    return;
  }
  if (v == 0.0) v = 0.0; // avoid -0.000
  char buf[64];
  auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::fixed, precision);
  if (ec != std::errc{}) {
    out.append("0");
    return;
  }
  // Trim trailing zeros and trailing decimal point for compact JSON (match Python/Rust formatting).
  char *end = ptr;
  while (end > buf && *(end - 1) == '0') --end;
  if (end > buf && *(end - 1) == '.') --end;
  if (end == buf || (end == buf + 2 && buf[0] == '-' && buf[1] == '0')) {
    out.push_back('0');
    return;
  }
  out.append(buf, static_cast<size_t>(end - buf));
}

float clampRound3(double v) noexcept {
  const double clamped = std::clamp(v, -100.0, 100.0);
  const double rounded = std::round(clamped * 1000.0) / 1000.0;
  return static_cast<float>(rounded == 0.0 ? 0.0 : rounded);
}

double round4(double v) noexcept {
  const double rounded = std::round(v * 10000.0) / 10000.0;
  return rounded == 0.0 ? 0.0 : rounded;
}

} // namespace

std::optional<float> PersonaSteeringHook::parseScaleText(std::string_view text, float defaultScale) noexcept {
  text = trimWhitespace(text);
  if (text.empty()) return std::nullopt;
  if (text.front() != '{') {
    if (auto num = parseNumberToken(text)) return clampScale(*num);
    return std::nullopt;
  }
  size_t pos = 1;
  if (!skipJsonWs(text, pos)) return std::nullopt;
  std::optional<std::string_view> enabledVal;
  std::optional<std::string_view> scaleVal;
  if (text[pos] == '}') {
    ++pos;
  } else {
    while (true) {
      std::string_view key;
      if (!consumeJsonString(text, pos, key)) return std::nullopt;
      if (!skipJsonWs(text, pos) || text[pos] != ':') return std::nullopt;
      ++pos;
      std::string_view val;
      if (!consumeJsonValue(text, pos, val, 1)) return std::nullopt;
      if (key == "enabled") enabledVal = val;
      else if (key == "scale") scaleVal = val;
      if (!skipJsonWs(text, pos)) return std::nullopt;
      if (text[pos] == '}') {
        ++pos;
        break;
      }
      if (text[pos] != ',') return std::nullopt;
      ++pos;
      if (!skipJsonWs(text, pos)) return std::nullopt;
    }
  }
  if (skipJsonWs(text, pos)) return std::nullopt; // trailing junk after top-level '}'

  if (enabledVal) {
    if (*enabledVal == "false") return 0.0f;
    if (*enabledVal != "true") return std::nullopt;
  }
  if (scaleVal) {
    if (*scaleVal == "null") {
      if (enabledVal && *enabledVal == "true") return clampScale(defaultScale);
      return std::nullopt;
    }
    if (auto num = parseNumberToken(*scaleVal)) return clampScale(*num);
    return std::nullopt;
  }
  if (enabledVal && *enabledVal == "true") return clampScale(defaultScale);
  return std::nullopt;
}

std::unique_ptr<PersonaSteeringHook> PersonaSteeringHook::fromEnv(uint32_t expectedHiddenDim) {
  const char *binEnv = std::getenv("SPLASH_PERSONA_BIN");
  if (!binEnv || !*binEnv) return nullptr;
  float defaultScale = 0.65f;
  if (const char *scaleEnv = std::getenv("SPLASH_PERSONA_SCALE"); scaleEnv && *scaleEnv) {
    if (auto parsed = parseNumberToken(scaleEnv)) defaultScale = clampScale(*parsed);
  }
  std::optional<std::filesystem::path> scaleFile;
  if (const char *fileEnv = std::getenv("SPLASH_PERSONA_SCALE_FILE"); fileEnv && *fileEnv) {
    scaleFile = std::filesystem::path(fileEnv);
  }
  return loadFromBinary(std::filesystem::path(binEnv), expectedHiddenDim, defaultScale, std::move(scaleFile));
}

std::unique_ptr<PersonaSteeringHook>
PersonaSteeringHook::loadFromBinary(const std::filesystem::path &binPath, uint32_t expectedHiddenDim,
                                    float defaultScale, std::optional<std::filesystem::path> scaleFile) {
  std::ifstream in(binPath, std::ios::binary);
  if (!in) {
    writeStderrLine("samira persona hook: failed to open " + binPath.string());
    return nullptr;
  }
  char magic[4]{};
  in.read(magic, 4);
  uint32_t version = 0, hiddenDim = 0, normMode = 0, rmsPreserving = 0, scope = 0, layerCount = 0;
  float thinkScale = 0.0f, replyScale = 0.0f;
  if (!in || std::memcmp(magic, kPersonaMagic, 4) != 0 || !readExact(in, version) || version != 1 ||
      !readExact(in, hiddenDim) || !readExact(in, normMode) || !readExact(in, rmsPreserving) ||
      !readExact(in, scope) || !readExact(in, thinkScale) || !readExact(in, replyScale) ||
      !readExact(in, layerCount)) {
    writeStderrLine("samira persona hook: invalid header in " + binPath.string());
    return nullptr;
  }
  if (hiddenDim != expectedHiddenDim || normMode > 1 || rmsPreserving > 1 || scope > 3 || layerCount == 0 ||
      layerCount > kSamiraMaxPersonaLayers || !std::isfinite(thinkScale) || !std::isfinite(replyScale) ||
      thinkScale < 0.0f || thinkScale > 2.0f || replyScale < 0.0f || replyScale > 2.0f) {
    writeStderrLine("samira persona hook: incompatible metadata or hiddenDim=" + std::to_string(hiddenDim) +
                    " expected=" + std::to_string(expectedHiddenDim));
    return nullptr;
  }

  auto hook = std::make_unique<PersonaSteeringHook>();
  hook->hiddenDim_ = hiddenDim;
  hook->normMode_ = normMode;
  hook->rmsPreserving_ = rmsPreserving != 0;
  hook->scope_ = scope;
  hook->thinkScale_ = thinkScale;
  hook->replyScale_ = replyScale;
  hook->defaultScale_ = clampScale(defaultScale);
  hook->liveScale_ = hook->defaultScale_;
  hook->scaleFile_ = std::move(scaleFile);

  for (uint32_t i = 0; i < layerCount; ++i) {
    uint32_t layerIdx = 0;
    std::vector<float> delta;
    if (!readExact(in, layerIdx) || layerIdx >= 256 || hook->layerDeltas_.contains(layerIdx) ||
        !readFloats(in, delta, hiddenDim)) {
      writeStderrLine("samira persona hook: invalid or duplicate layer delta in " + binPath.string());
      return nullptr;
    }
    hook->layerDeltas_.emplace(layerIdx, std::move(delta));
  }
  if (in.peek() != std::char_traits<char>::eof()) {
    writeStderrLine("samira persona hook: unexpected trailing bytes in " + binPath.string());
    return nullptr;
  }
  static_cast<void>(hook->liveScale(true));
  writeStderrLine("samira persona hook: loaded " + std::to_string(hook->layerDeltas_.size()) +
                  " layers (hidden=" + std::to_string(hiddenDim) +
                  ", scale=" + std::to_string(hook->liveScale_) + ")");
  return hook;
}

float PersonaSteeringHook::liveScale(bool force) {
  if (!scaleFile_) return liveScale_;
  const double now = awakeMilliseconds();
  if (!force && (now - lastPollMs_) < kScalePollIntervalMs) return liveScale_;
  lastPollMs_ = now;

  struct stat st {};
  if (::stat(scaleFile_->c_str(), &st) != 0) return liveScale_;
  const int64_t mSec = static_cast<int64_t>(st.st_mtimespec.tv_sec);
  const int64_t mNsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
  const int64_t sz = static_cast<int64_t>(st.st_size);
  const uint64_t ino = static_cast<uint64_t>(st.st_ino);
  if (hasFileSig_ && mSec == fileMtimeSec_ && mNsec == fileMtimeNsec_ && sz == fileSize_ && ino == fileIno_) {
    return liveScale_;
  }
  if (sz < 0 || sz > 4096) return liveScale_;
  std::ifstream in(*scaleFile_);
  if (!in) return liveScale_;
  char buf[4096];
  in.read(buf, sizeof(buf));
  const std::streamsize got = in.gcount();
  if (got <= 0 || in.bad()) return liveScale_;
  hasFileSig_ = true;
  fileMtimeSec_ = mSec;
  fileMtimeNsec_ = mNsec;
  fileSize_ = sz;
  fileIno_ = ino;
  if (auto parsed = parseScaleText(std::string_view(buf, static_cast<size_t>(got)), defaultScale_)) {
    liveScale_ = *parsed;
  }
  return liveScale_;
}

float PersonaSteeringHook::gainFor(const PersonaPhaseState &phase, float scale) const noexcept {
  if (phase.inToolCall) return 0.0f;
  const float s = clampScale(scale);
  if (s <= 1e-6f) return 0.0f;
  switch (scope_) {
  case 0: // dual_phase
    return s * (phase.inThink ? thinkScale_ : replyScale_);
  case 1: // reply_only
    return phase.inThink ? 0.0f : s;
  case 2: // think_only
    return phase.inThink ? s : 0.0f;
  case 3: // all_decode
    return s;
  default:
    return 0.0f;
  }
}

std::unique_ptr<InteroceptionHook> InteroceptionHook::fromEnv(uint32_t expectedHiddenDim) {
  const char *raw = std::getenv("SPLASH_INTEROCEPTION_BIN");
  if (!raw || !*raw) return nullptr;
  return loadFromBinary(std::filesystem::path(raw), expectedHiddenDim);
}

std::unique_ptr<InteroceptionHook> InteroceptionHook::loadFromBinary(const std::filesystem::path &binPath,
                                                                     uint32_t expectedHiddenDim) {
  std::ifstream in(binPath, std::ios::binary);
  if (!in) {
    writeStderrLine("samira interoception hook: failed to open " + binPath.string());
    return nullptr;
  }
  char magic[4]{};
  uint32_t version = 0, layer = 0, hiddenDim = 0, pcaDim = 0, numAxes = 0, verLen = 0;
  in.read(magic, 4);
  if (!in || std::memcmp(magic, kInteroMagic, 4) != 0 || !readExact(in, version) || version != 1 ||
      !readExact(in, layer) || !readExact(in, hiddenDim) || !readExact(in, pcaDim) ||
      !readExact(in, numAxes) || !readExact(in, verLen)) {
    writeStderrLine("samira interoception hook: invalid header in " + binPath.string());
    return nullptr;
  }
  if (layer == 0 || layer >= 256 || hiddenDim != expectedHiddenDim || pcaDim != 16 || numAxes == 0 ||
      numAxes > kSamiraMaxAxes || verLen == 0 || verLen > 64) {
    writeStderrLine("samira interoception hook: incompatible basis dimensions");
    return nullptr;
  }
  std::string basisVer(verLen, '\0');
  in.read(basisVer.data(), static_cast<std::streamsize>(verLen));
  if (!in || !isValidBasisVersion(basisVer)) {
    writeStderrLine("samira interoception hook: invalid basis version string");
    return nullptr;
  }

  auto hook = std::make_unique<InteroceptionHook>();
  hook->layer_ = layer;
  hook->hiddenDim_ = hiddenDim;
  hook->pcaDim_ = pcaDim;
  hook->numAxes_ = numAxes;
  hook->basisVersion_ = std::move(basisVer);

  if (!readFloats(in, hook->globalMean_, hiddenDim) ||
      !readFloats(in, hook->wPca16T_, size_t{pcaDim} * hiddenDim) ||
      !readFloats(in, hook->wAxesT_, size_t{numAxes} * hiddenDim) ||
      !readFloats(in, hook->axisMean_, numAxes) || !readFloats(in, hook->axisStd_, numAxes)) {
    writeStderrLine("samira interoception hook: truncated or non-finite basis arrays");
    return nullptr;
  }
  if (in.peek() != std::char_traits<char>::eof()) {
    writeStderrLine("samira interoception hook: unexpected trailing bytes in " + binPath.string());
    return nullptr;
  }
  for (float s : hook->axisStd_) {
    if (!std::isfinite(s) || s < kSamiraMinAxisStd) {
      writeStderrLine("samira interoception hook: axis_std below minimum floor");
      return nullptr;
    }
  }
  writeStderrLine("samira interoception hook: loaded layer=" + std::to_string(layer) +
                  " basis=" + hook->basisVersion_ + " axes=" + std::to_string(numAxes) +
                  " hidden=" + std::to_string(hiddenDim));
  return hook;
}

void InteroceptionHook::observeToken(InteroceptionState &state, const float *row, uint32_t tokenId,
                                     uint32_t thinkEndTokenId, bool stopsThinking) const {
  if (!state.inThink || !row) return;
  if (tokenId == thinkEndTokenId || stopsThinking) {
    state.inThink = false;
    return;
  }
  if (state.meanSum.size() != hiddenDim_) state.meanSum.assign(hiddenDim_, 0.0);
  for (uint32_t i = 0; i < hiddenDim_; ++i) {
    const float v = row[i];
    if (!std::isfinite(v)) return;
  }
  for (uint32_t i = 0; i < hiddenDim_; ++i) state.meanSum[i] += static_cast<double>(row[i]);
  ++state.thinkTokens;

  if (state.sTokens.size() / numAxes_ < kSamiraMaxTraceTokens) {
    for (uint32_t k = 0; k < numAxes_; ++k) {
      const float *w = wAxesT_.data() + size_t{k} * hiddenDim_;
      double acc = 0.0;
      for (uint32_t i = 0; i < hiddenDim_; ++i) {
        const double xc = static_cast<double>(row[i]) - static_cast<double>(globalMean_[i]);
        acc += xc * static_cast<double>(w[i]);
      }
      const double z = (acc - static_cast<double>(axisMean_[k])) / static_cast<double>(axisStd_[k]);
      state.sTokens.push_back(std::isfinite(z) ? clampRound3(z) : 0.0f);
    }
  }
}

std::string InteroceptionHook::finalizeJson(const InteroceptionState &state) const {
  if (state.thinkTokens == 0 || state.meanSum.size() != hiddenDim_) return {};
  const double invN = 1.0 / static_cast<double>(state.thinkTokens);
  std::vector<double> xc(hiddenDim_);
  for (uint32_t i = 0; i < hiddenDim_; ++i) {
    const double v = state.meanSum[i] * invN - static_cast<double>(globalMean_[i]);
    if (!std::isfinite(v)) return {};
    xc[i] = v;
  }

  std::vector<double> z16(pcaDim_, 0.0);
  double zNormSq = 0.0;
  for (uint32_t j = 0; j < pcaDim_; ++j) {
    const float *w = wPca16T_.data() + size_t{j} * hiddenDim_;
    double acc = 0.0;
    for (uint32_t i = 0; i < hiddenDim_; ++i) acc += xc[i] * static_cast<double>(w[i]);
    if (!std::isfinite(acc)) return {};
    z16[j] = acc;
    zNormSq += acc * acc;
  }
  const double zNorm = std::sqrt(zNormSq);
  if (zNorm > 1e-8) {
    for (double &v : z16) v /= zNorm;
  } else {
    std::fill(z16.begin(), z16.end(), 0.0);
  }

  std::vector<float> axes(numAxes_, 0.0f);
  for (uint32_t k = 0; k < numAxes_; ++k) {
    const float *w = wAxesT_.data() + size_t{k} * hiddenDim_;
    double acc = 0.0;
    for (uint32_t i = 0; i < hiddenDim_; ++i) acc += xc[i] * static_cast<double>(w[i]);
    const double z = (acc - static_cast<double>(axisMean_[k])) / static_cast<double>(axisStd_[k]);
    if (!std::isfinite(z)) return {};
    axes[k] = clampRound3(z);
  }

  std::string out;
  out.reserve(512 + state.sTokens.size() * 10);
  out.append("{\"layer\":");
  out.append(std::to_string(layer_));
  out.append(",\"basis\":");
  out.append(escapeJsonString(basisVersion_));
  out.append(",\"think_tokens\":");
  out.append(std::to_string(state.thinkTokens));
  out.append(",\"s\":[");
  for (uint32_t k = 0; k < numAxes_; ++k) {
    if (k) out.push_back(',');
    appendFixedFloat(out, static_cast<double>(axes[k]), 3);
  }
  out.append("],\"z16\":[");
  for (uint32_t j = 0; j < pcaDim_; ++j) {
    if (j) out.push_back(',');
    appendFixedFloat(out, round4(z16[j]), 4);
  }
  out.append("],\"s_tokens\":[");
  const size_t nToks = state.sTokens.size() / numAxes_;
  for (size_t t = 0; t < nToks; ++t) {
    if (t) out.push_back(',');
    out.push_back('[');
    for (uint32_t k = 0; k < numAxes_; ++k) {
      if (k) out.push_back(',');
      appendFixedFloat(out, static_cast<double>(state.sTokens[t * numAxes_ + k]), 3);
    }
    out.push_back(']');
  }
  out.append("]}");
  return out;
}

} // namespace splash::model
