#include "model/SamiraHooks.hpp"

#include "StderrLine.hpp"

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
