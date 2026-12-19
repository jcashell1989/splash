#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace splash::model {

inline constexpr uint32_t kSamiraMaxAxes = 8;
inline constexpr uint32_t kSamiraMaxTraceTokens = 4096;
inline constexpr float kSamiraMinAxisStd = 1e-6f;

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
