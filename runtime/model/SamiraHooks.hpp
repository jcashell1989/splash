#pragma once

#include "metal/MetalBackend.hpp"

#include <array>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace splash::model {

inline constexpr uint32_t kSamiraThinkStartTokenId = 248068;
inline constexpr uint32_t kSamiraThinkEndTokenId = 248069;
inline constexpr uint32_t kSamiraToolCallStartTokenId = 248058;
inline constexpr uint32_t kSamiraToolCallEndTokenId = 248059;
inline constexpr uint32_t kSamiraMaxTraceTokens = 4096;
inline constexpr uint32_t kSamiraMaxAxes = 8;

struct PersonaPhaseState final {
  bool inThink = true;
  bool inToolCall = false;

  void reset() noexcept {
    inThink = true;
    inToolCall = false;
  }

  void observeToken(uint32_t tokenId) noexcept {
    if (tokenId == kSamiraThinkEndTokenId) {
      inThink = false;
    } else if (tokenId == kSamiraThinkStartTokenId) {
      inThink = true;
    } else if (tokenId == kSamiraToolCallStartTokenId) {
      inToolCall = true;
    } else if (tokenId == kSamiraToolCallEndTokenId) {
      inToolCall = false;
    }
  }
};

class PersonaSteeringHook final {
public:
  // Loads from SPLASH_PERSONA_BIN if set; returns nullptr when unset or incompatible.
  static std::unique_ptr<PersonaSteeringHook> fromEnv(metal::MetalBackend &backend,
                                                      uint32_t expectedHiddenDim);

  // Loads from an explicit SMPR binary path (for unit tests and direct use).
  static std::unique_ptr<PersonaSteeringHook> load(const std::filesystem::path &binPath,
                                                   metal::MetalBackend *backend,
                                                   uint32_t expectedHiddenDim,
                                                   float defaultScale,
                                                   std::optional<std::filesystem::path> scaleFile);

  [[nodiscard]] uint32_t hiddenDim() const noexcept { return hiddenDim_; }
  [[nodiscard]] uint32_t normMode() const noexcept { return normMode_; }
  [[nodiscard]] bool rmsPreserving() const noexcept { return rmsPreserving_; }
  [[nodiscard]] bool steersLayer(uint32_t weightLayer) const noexcept {
    return layerDeltas_.contains(weightLayer);
  }
  [[nodiscard]] const metal::MetalBuffer *deltaBuffer(uint32_t weightLayer) const noexcept {
    auto it = deltaBuffers_.find(weightLayer);
    return it == deltaBuffers_.end() ? nullptr : &it->second;
  }

  // Polls scaleFile (if configured) at most once every 2 seconds.
  [[nodiscard]] float liveScale(bool force = false);
  [[nodiscard]] float gainFor(const PersonaPhaseState &phase, float scale) const noexcept;

  // Parses plain float or JSON {"scale": ...} / {"enabled": bool} scale text.
  [[nodiscard]] static std::optional<float> parseScaleText(std::string_view text,
                                                           float defaultScale) noexcept;

private:
  uint32_t hiddenDim_ = 0;
  uint32_t normMode_ = 0;
  bool rmsPreserving_ = true;
  uint32_t scope_ = 0;
  float thinkScale_ = 0.45f;
  float replyScale_ = 1.0f;
  float defaultScale_ = 0.65f;
  float liveScale_ = 0.65f;
  std::optional<std::filesystem::path> scaleFile_;
  bool hasFileSig_ = false;
  int64_t fileMtimeSec_ = 0;
  int64_t fileMtimeNsec_ = 0;
  int64_t fileSize_ = 0;
  uint64_t fileIno_ = 0;
  double lastPollMs_ = -1e9;
  std::unordered_map<uint32_t, std::vector<float>> layerDeltas_;
  std::unordered_map<uint32_t, metal::MetalBuffer> deltaBuffers_;
};

struct InteroceptionState final {
  bool inThink = true;
  uint32_t thinkTokens = 0;
  std::vector<double> vecSum;
  std::deque<std::array<float, kSamiraMaxAxes>> sTokens;
  bool sTokensValid = true;

  void reset() noexcept {
    inThink = true;
    thinkTokens = 0;
    vecSum.clear();
    sTokens.clear();
    sTokensValid = true;
  }
};

class InteroceptionHook final {
public:
  // Loads from SPLASH_INTEROCEPTION_BIN if set; returns nullptr when unset or incompatible.
  static std::unique_ptr<InteroceptionHook> fromEnv(uint32_t expectedHiddenDim);

  // Loads from an explicit SMIN binary path (for unit tests and direct use).
  static std::unique_ptr<InteroceptionHook> load(const std::filesystem::path &binPath,
                                                 uint32_t expectedHiddenDim);

  [[nodiscard]] uint32_t layer() const noexcept { return layer_; }
  [[nodiscard]] uint32_t hiddenDim() const noexcept { return hiddenDim_; }
  [[nodiscard]] uint32_t pcaDim() const noexcept { return pcaDim_; }
  [[nodiscard]] uint32_t numAxes() const noexcept { return numAxes_; }
  [[nodiscard]] const std::string &basisVersion() const noexcept { return basisVersion_; }

  // Observes one accepted token's post-layer fp32 stream row [hiddenDim].
  // Halts immediately when emittedTokenId == kSamiraThinkEndTokenId.
  void observeToken(InteroceptionState &state, const float *row,
                    uint32_t emittedTokenId,
                    uint32_t thinkEndTokenId = kSamiraThinkEndTokenId) const;

  // Computes the compact JSON payload matching omlx_interoception.py, or "" if empty.
  [[nodiscard]] std::string finalizeJson(const InteroceptionState &state) const;

private:
  uint32_t layer_ = 24;
  uint32_t hiddenDim_ = 0;
  uint32_t pcaDim_ = 16;
  uint32_t numAxes_ = 3;
  std::string basisVersion_;
  std::vector<float> globalMean_;   // [hiddenDim]
  std::vector<float> wPca16T_;      // [pcaDim * hiddenDim]
  std::vector<float> wAxesT_;       // [numAxes * hiddenDim]
  std::vector<float> wAxesScaledT_; // [numAxes * hiddenDim]
  std::vector<float> axisMean_;     // [numAxes]
  std::vector<float> axisStd_;      // [numAxes]
  std::vector<float> axisMeanScaled_;
};

} // namespace splash::model
