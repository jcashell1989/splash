#include "model/SamiraHooks.hpp"

#include "AwakeClock.hpp"
#include "StderrLine.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace splash::model {
namespace {

constexpr float kMaxAxisAbs = 100.0f;
constexpr double kScalePollIntervalMs = 2000.0;

float clampScale(float value) noexcept {
  if (!std::isfinite(value)) return 0.0f;
  return std::clamp(value, 0.0f, 1.0f);
}

float clampRound3(double value) noexcept {
  if (value > double{kMaxAxisAbs}) value = double{kMaxAxisAbs};
  if (value < -double{kMaxAxisAbs}) value = -double{kMaxAxisAbs};
  return static_cast<float>(std::round(value * 1000.0) / 1000.0);
}

double round4(double value) noexcept {
  return std::round(value * 10000.0) / 10000.0;
}

template <typename T>
bool readExact(std::ifstream &in, T &out) {
  in.read(reinterpret_cast<char *>(&out), sizeof(T));
  return static_cast<bool>(in);
}

bool readFloats(std::ifstream &in, std::vector<float> &out, size_t count) {
  out.resize(count);
  in.read(reinterpret_cast<char *>(out.data()),
          static_cast<std::streamsize>(count * sizeof(float)));
  if (!in) return false;
  for (float v : out) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}

std::string_view trimWhitespace(std::string_view text) noexcept {
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t' ||
                           text.front() == '\r' || text.front() == '\n')) {
    text.remove_prefix(1);
  }
  while (!text.empty() && (text.back() == ' ' || text.back() == '\t' ||
                           text.back() == '\r' || text.back() == '\n')) {
    text.remove_suffix(1);
  }
  return text;
}

std::optional<float> parseNumberToken(std::string_view token) noexcept {
  token = trimWhitespace(token);
  if (token.empty() || token.size() > 64) return std::nullopt;
  char buf[65];
  std::memcpy(buf, token.data(), token.size());
  buf[token.size()] = '\0';
  char *end = nullptr;
  const float val = std::strtof(buf, &end);
  if (end != buf + token.size() || !std::isfinite(val)) return std::nullopt;
  return val;
}

std::string escapeJsonString(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(static_cast<char>(c));
    } else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
      out.append(buf);
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  out.push_back('"');
  return out;
}

void appendFloat3(std::string &out, float v) {
  char buf[32];
  if (std::fabs(v) < 0.0005f) v = 0.0f;
  const int n = std::snprintf(buf, sizeof(buf), "%.3f", static_cast<double>(v));
  if (n <= 0) {
    out.append("0");
    return;
  }
  std::string_view s(buf, static_cast<size_t>(n));
  while (s.size() > 1 && s.back() == '0' && s.find('.') != std::string_view::npos)
    s.remove_suffix(1);
  if (!s.empty() && s.back() == '.') s.remove_suffix(1);
  out.append(s);
}

void appendFloat4(std::string &out, double v) {
  char buf[32];
  if (std::fabs(v) < 0.00005) v = 0.0;
  const int n = std::snprintf(buf, sizeof(buf), "%.4f", v);
  if (n <= 0) {
    out.append("0");
    return;
  }
  std::string_view s(buf, static_cast<size_t>(n));
  while (s.size() > 1 && s.back() == '0' && s.find('.') != std::string_view::npos)
    s.remove_suffix(1);
  if (!s.empty() && s.back() == '.') s.remove_suffix(1);
  out.append(s);
}

} // namespace

std::optional<float> PersonaSteeringHook::parseScaleText(std::string_view text,
                                                         float defaultScale) noexcept {
  text = trimWhitespace(text);
  if (text.empty()) return std::nullopt;
  if (text.front() != '{') {
    if (auto num = parseNumberToken(text)) return clampScale(*num);
    return std::nullopt;
  }
  if (text.size() < 2 || text.back() != '}') return std::nullopt;
  // Minimal allocation-free JSON object parser for {"enabled": bool, "scale": number}.
  auto findKeyValue = [&](std::string_view quotedKey) -> std::optional<std::string_view> {
    size_t pos = text.find(quotedKey);
    if (pos == std::string_view::npos) return std::nullopt;
    pos += quotedKey.size();
    while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' ||
                                 text[pos] == '\r' || text[pos] == '\n'))
      ++pos;
    if (pos >= text.size() || text[pos] != ':') return std::nullopt;
    ++pos;
    while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' ||
                                 text[pos] == '\r' || text[pos] == '\n'))
      ++pos;
    size_t end = pos;
    while (end < text.size() && text[end] != ',' && text[end] != '}') ++end;
    return trimWhitespace(text.substr(pos, end - pos));
  };
  if (auto enabled = findKeyValue("\"enabled\"")) {
    if (*enabled == "false") return 0.0f;
    if (*enabled != "true") return std::nullopt;
  }
  if (auto scale = findKeyValue("\"scale\"")) {
    if (*scale == "null") {
      if (auto enabled = findKeyValue("\"enabled\""); enabled && *enabled == "true")
        return clampScale(defaultScale);
      return std::nullopt;
    }
    if (auto num = parseNumberToken(*scale)) return clampScale(*num);
    return std::nullopt;
  }
  if (auto enabled = findKeyValue("\"enabled\""); enabled && *enabled == "true") {
    return clampScale(defaultScale);
  }
  return std::nullopt;
}

std::unique_ptr<PersonaSteeringHook>
PersonaSteeringHook::fromEnv(metal::MetalBackend &backend, uint32_t expectedHiddenDim) {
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
  return load(std::filesystem::path(binEnv), &backend, expectedHiddenDim, defaultScale,
              std::move(scaleFile));
}

std::unique_ptr<PersonaSteeringHook>
PersonaSteeringHook::load(const std::filesystem::path &binPath, metal::MetalBackend *backend,
                          uint32_t expectedHiddenDim, float defaultScale,
                          std::optional<std::filesystem::path> scaleFile) {
  std::ifstream in(binPath, std::ios::binary);
  if (!in) {
    writeStderrLine("samira persona hook: failed to open " + binPath.string());
    return nullptr;
  }
  char magic[4]{};
  in.read(magic, 4);
  uint32_t version = 0, hiddenDim = 0, normMode = 0, rmsPreserving = 0, scope = 0, layerCount = 0;
  float thinkScale = 0.0f, replyScale = 0.0f;
  if (!in || std::memcmp(magic, "SMPR", 4) != 0 || !readExact(in, version) || version != 1 ||
      !readExact(in, hiddenDim) || !readExact(in, normMode) || !readExact(in, rmsPreserving) ||
      !readExact(in, scope) || !readExact(in, thinkScale) || !readExact(in, replyScale) ||
      !readExact(in, layerCount)) {
    writeStderrLine("samira persona hook: invalid header in " + binPath.string());
    return nullptr;
  }
  if (hiddenDim != expectedHiddenDim || normMode > 1 || rmsPreserving > 1 || scope > 3 ||
      layerCount == 0 || layerCount > 20 || !std::isfinite(thinkScale) ||
      !std::isfinite(replyScale)) {
    writeStderrLine("samira persona hook: incompatible metadata or hiddenDim=" +
                    std::to_string(hiddenDim) + " expected=" + std::to_string(expectedHiddenDim));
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
    if (!readExact(in, layerIdx) || layerIdx >= 256 || !readFloats(in, delta, hiddenDim)) {
      writeStderrLine("samira persona hook: invalid layer delta in " + binPath.string());
      return nullptr;
    }
    if (backend) {
      metal::MetalBuffer buf = backend->allocateBuffer(
          uint64_t{hiddenDim} * sizeof(float), metal::BufferStorage::Shared,
          "samira_persona_L" + std::to_string(layerIdx));
      std::memcpy(buf.contents(), delta.data(), delta.size() * sizeof(float));
      hook->deltaBuffers_.emplace(layerIdx, std::move(buf));
    }
    hook->layerDeltas_.emplace(layerIdx, std::move(delta));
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

  struct stat st{};
  if (::stat(scaleFile_->c_str(), &st) != 0) {
    hasFileSig_ = false;
    liveScale_ = defaultScale_;
    return liveScale_;
  }
  const int64_t sec = static_cast<int64_t>(st.st_mtimespec.tv_sec);
  const int64_t nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
  const int64_t size = static_cast<int64_t>(st.st_size);
  const uint64_t ino = static_cast<uint64_t>(st.st_ino);
  if (hasFileSig_ && fileMtimeSec_ == sec && fileMtimeNsec_ == nsec && fileSize_ == size &&
      fileIno_ == ino) {
    return liveScale_;
  }
  std::ifstream in(*scaleFile_);
  if (!in) return liveScale_;
  std::ostringstream ss;
  ss << in.rdbuf();
  if (auto parsed = parseScaleText(ss.str(), defaultScale_)) {
    if (std::fabs(*parsed - liveScale_) > 1e-6f) {
      writeStderrLine("samira persona hook: updated live scale " + std::to_string(liveScale_) +
                      " -> " + std::to_string(*parsed));
    }
    liveScale_ = *parsed;
    hasFileSig_ = true;
    fileMtimeSec_ = sec;
    fileMtimeNsec_ = nsec;
    fileSize_ = size;
    fileIno_ = ino;
  }
  return liveScale_;
}

float PersonaSteeringHook::gainFor(const PersonaPhaseState &phase, float scale) const noexcept {
  if (phase.inToolCall || std::fabs(scale) <= 1e-6f) return 0.0f;
  float mult = 1.0f;
  switch (scope_) {
  case 0: // dual_phase
    mult = phase.inThink ? thinkScale_ : replyScale_;
    break;
  case 1: // reply_only
    mult = phase.inThink ? 0.0f : 1.0f;
    break;
  case 2: // think_only
    mult = phase.inThink ? 1.0f : 0.0f;
    break;
  default: // all_decode
    mult = 1.0f;
    break;
  }
  return scale * mult;
}

std::unique_ptr<InteroceptionHook> InteroceptionHook::fromEnv(uint32_t expectedHiddenDim) {
  const char *binEnv = std::getenv("SPLASH_INTEROCEPTION_BIN");
  if (!binEnv || !*binEnv) return nullptr;
  return load(std::filesystem::path(binEnv), expectedHiddenDim);
}

std::unique_ptr<InteroceptionHook>
InteroceptionHook::load(const std::filesystem::path &binPath, uint32_t expectedHiddenDim) {
  std::ifstream in(binPath, std::ios::binary);
  if (!in) {
    writeStderrLine("samira interoception hook: failed to open " + binPath.string());
    return nullptr;
  }
  char magic[4]{};
  in.read(magic, 4);
  uint32_t version = 0, layer = 0, hiddenDim = 0, pcaDim = 0, numAxes = 0, verLen = 0;
  if (!in || std::memcmp(magic, "SMIN", 4) != 0 || !readExact(in, version) || version != 1 ||
      !readExact(in, layer) || !readExact(in, hiddenDim) || !readExact(in, pcaDim) ||
      !readExact(in, numAxes) || !readExact(in, verLen)) {
    writeStderrLine("samira interoception hook: invalid header in " + binPath.string());
    return nullptr;
  }
  if (layer >= 256 || hiddenDim != expectedHiddenDim || pcaDim != 16 || numAxes == 0 ||
      numAxes > kSamiraMaxAxes || verLen == 0 || verLen > 64) {
    writeStderrLine("samira interoception hook: incompatible basis dimensions");
    return nullptr;
  }
  std::string basisVer(verLen, '\0');
  in.read(basisVer.data(), static_cast<std::streamsize>(verLen));
  if (!in) return nullptr;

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
  for (float s : hook->axisStd_) {
    if (s <= 0.0f) return nullptr;
  }
  hook->wAxesScaledT_.resize(size_t{numAxes} * hiddenDim);
  hook->axisMeanScaled_.resize(numAxes);
  for (uint32_t k = 0; k < numAxes; ++k) {
    const float invStd = 1.0f / hook->axisStd_[k];
    hook->axisMeanScaled_[k] = hook->axisMean_[k] * invStd;
    const float *src = hook->wAxesT_.data() + size_t{k} * hiddenDim;
    float *dst = hook->wAxesScaledT_.data() + size_t{k} * hiddenDim;
    for (uint32_t i = 0; i < hiddenDim; ++i) dst[i] = src[i] * invStd;
  }
  writeStderrLine("samira interoception hook: loaded layer=" + std::to_string(layer) +
                  " basis=" + hook->basisVersion_ + " axes=" + std::to_string(numAxes) +
                  " hidden=" + std::to_string(hiddenDim));
  return hook;
}

void InteroceptionHook::observeToken(InteroceptionState &state, const float *row,
                                     uint32_t emittedTokenId,
                                     uint32_t thinkEndTokenId) const {
  if (!state.inThink || !row) return;
  if (emittedTokenId == thinkEndTokenId) {
    state.inThink = false;
    return;
  }
  if (state.vecSum.empty()) state.vecSum.assign(hiddenDim_, 0.0);
  for (uint32_t i = 0; i < hiddenDim_; ++i) {
    if (!std::isfinite(row[i])) {
      state.sTokensValid = false;
      return;
    }
  }
  for (uint32_t i = 0; i < hiddenDim_; ++i) state.vecSum[i] += static_cast<double>(row[i]);
  ++state.thinkTokens;

  if (state.sTokensValid) {
    std::array<float, kSamiraMaxAxes> proj{};
    for (uint32_t k = 0; k < numAxes_; ++k) {
      const float *w = wAxesScaledT_.data() + size_t{k} * hiddenDim_;
      double acc = 0.0;
      for (uint32_t i = 0; i < hiddenDim_; ++i) {
        acc += static_cast<double>(row[i] - globalMean_[i]) * static_cast<double>(w[i]);
      }
      const double z = acc - static_cast<double>(axisMeanScaled_[k]);
      if (!std::isfinite(z)) {
        state.sTokensValid = false;
        break;
      }
      proj[k] = clampRound3(z);
    }
    if (state.sTokensValid) {
      if (state.sTokens.size() >= kSamiraMaxTraceTokens) state.sTokens.pop_front();
      state.sTokens.push_back(proj);
    }
  }
}

std::string InteroceptionHook::finalizeJson(const InteroceptionState &state) const {
  if (state.thinkTokens == 0 || state.vecSum.size() != hiddenDim_) return {};
  std::vector<double> xc(hiddenDim_);
  const double invCount = 1.0 / static_cast<double>(state.thinkTokens);
  for (uint32_t i = 0; i < hiddenDim_; ++i) {
    const double v = state.vecSum[i] * invCount - static_cast<double>(globalMean_[i]);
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
  if (zNorm > 1e-8 && std::isfinite(zNorm)) {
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
  out.reserve(512 + state.sTokens.size() * 24);
  out.append("{\"layer\":");
  out.append(std::to_string(layer_));
  out.append(",\"basis\":");
  out.append(escapeJsonString(basisVersion_));
  out.append(",\"think_tokens\":");
  out.append(std::to_string(state.thinkTokens));
  out.append(",\"s\":[");
  for (uint32_t k = 0; k < numAxes_; ++k) {
    if (k) out.push_back(',');
    appendFloat3(out, axes[k]);
  }
  out.append("],\"z16\":[");
  for (uint32_t j = 0; j < pcaDim_; ++j) {
    if (j) out.push_back(',');
    appendFloat4(out, round4(z16[j]));
  }
  out.push_back(']');
  if (state.sTokensValid && !state.sTokens.empty()) {
    out.append(",\"s_tokens\":[");
    for (size_t t = 0; t < state.sTokens.size(); ++t) {
      if (t) out.push_back(',');
      out.push_back('[');
      for (uint32_t k = 0; k < numAxes_; ++k) {
        if (k) out.push_back(',');
        appendFloat3(out, state.sTokens[t][k]);
      }
      out.push_back(']');
    }
    out.push_back(']');
  }
  out.push_back('}');
  return out;
}

} // namespace splash::model
