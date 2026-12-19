#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace splash::model {

inline constexpr uint32_t kSamiraMaxAxes = 8;
inline constexpr uint32_t kSamiraMaxTraceTokens = 4096;
inline constexpr float kSamiraMinAxisStd = 1e-6f;
inline constexpr uint32_t kSamiraMaxPersonaLayers = 20;

struct PersonaPhaseState {
  bool inThink = false;
  bool inToolCall = false;

  void reset(bool startInThink = false) noexcept {
    inThink = startInThink;
    inToolCall = false;
  }

  void observeToken(uint32_t tokenId, uint32_t thinkStartId, uint32_t toolCallStartId,
                    bool stopsThinking) noexcept {
    if (tokenId == thinkStartId) {
      inThink = true;
      inToolCall = false;
      return;
    }
    if (stopsThinking) inThink = false;
    if (tokenId == toolCallStartId) {
      inThink = false;
      inToolCall = true;
    }
  }
};

class PersonaSteeringHook final {
public:
  // Loads from SPLASH_PERSONA_BIN (+ optional SPLASH_PERSONA_SCALE / SPLASH_PERSONA_SCALE_FILE).
  // Returns nullptr when unset or incompatible.
  [[nodiscard]] static std::unique_ptr<PersonaSteeringHook> fromEnv(uint32_t expectedHiddenDim);

  // Loads from an explicit SMPR binary path (for unit tests and direct use).
  [[nodiscard]] static std::unique_ptr<PersonaSteeringHook>
  loadFromBinary(const std::filesystem::path &binPath, uint32_t expectedHiddenDim, float defaultScale = 0.65f,
                 std::optional<std::filesystem::path> scaleFile = std::nullopt);

  [[nodiscard]] uint32_t hiddenDim() const noexcept { return hiddenDim_; }
  [[nodiscard]] uint32_t normMode() const noexcept { return normMode_; }
  [[nodiscard]] bool rmsPreserving() const noexcept { return rmsPreserving_; }
  [[nodiscard]] uint32_t scope() const noexcept { return scope_; }
  [[nodiscard]] float thinkScale() const noexcept { return thinkScale_; }
  [[nodiscard]] float replyScale() const noexcept { return replyScale_; }
  [[nodiscard]] bool steersLayer(uint32_t canonicalLayer) const noexcept {
    return layerDeltas_.contains(canonicalLayer);
  }
  [[nodiscard]] const std::unordered_map<uint32_t, std::vector<float>> &layerDeltas() const noexcept {
    return layerDeltas_;
  }

  // Polls scaleFile (if configured) at most once every 2 seconds.
  [[nodiscard]] float liveScale(bool force = false);
  [[nodiscard]] float gainFor(const PersonaPhaseState &phase, float scale) const noexcept;

  // Parses plain float or JSON {"scale": ...} / {"enabled": bool} scale text.
  [[nodiscard]] static std::optional<float> parseScaleText(std::string_view text, float defaultScale) noexcept;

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
};

struct InteroceptionState {
  bool inThink = false;
  uint32_t thinkTokens = 0;
  std::vector<double> meanSum;
  std::vector<float> sTokens; // flattened [thinkTokens][numAxes]

  void reset() noexcept {
    thinkTokens = 0;
    std::fill(meanSum.begin(), meanSum.end(), 0.0);
    sTokens.clear();
  }
};

class InteroceptionHook final {
public:
  [[nodiscard]] static std::unique_ptr<InteroceptionHook> fromEnv(uint32_t expectedHiddenDim);
  [[nodiscard]] static std::unique_ptr<InteroceptionHook> loadFromBinary(const std::filesystem::path &binPath,
                                                                         uint32_t expectedHiddenDim);

  [[nodiscard]] uint32_t layer() const noexcept { return layer_; }
  [[nodiscard]] uint32_t hiddenDim() const noexcept { return hiddenDim_; }
  [[nodiscard]] uint32_t pcaDim() const noexcept { return pcaDim_; }
  [[nodiscard]] uint32_t numAxes() const noexcept { return numAxes_; }
  [[nodiscard]] const std::string &basisVersion() const noexcept { return basisVersion_; }

  // Observe one thinking-token residual row (fp32, length hiddenDim_).
  // `thinkEndTokenId` is required so each model architecture passes its own end-of-think token.
  void observeToken(InteroceptionState &state, const float *row, uint32_t tokenId, uint32_t thinkEndTokenId,
                    bool stopsThinking = false) const;

  // Format compact JSON matching Samira's InteroceptionReading::from_json contract.
  // Returns empty string when no thinking tokens were observed.
  [[nodiscard]] std::string finalizeJson(const InteroceptionState &state) const;

private:
  uint32_t layer_ = 0;
  uint32_t hiddenDim_ = 0;
  uint32_t pcaDim_ = 16;
  uint32_t numAxes_ = 0;
  std::string basisVersion_;
  std::vector<float> globalMean_; // [hiddenDim]
  std::vector<float> wPca16T_;    // [pcaDim][hiddenDim]
  std::vector<float> wAxesT_;     // [numAxes][hiddenDim]
  std::vector<float> axisMean_;   // [numAxes]
  std::vector<float> axisStd_;    // [numAxes]
};

} // namespace splash::model
