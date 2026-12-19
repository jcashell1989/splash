#include "model/SamiraHooks.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace splash::model;

namespace {

int gFailures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    ++gFailures;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

void writeSmin(const std::filesystem::path &path, uint32_t layer, uint32_t hdim, uint32_t numAxes,
               const std::string &basisVer, const std::vector<float> &gmean, const std::vector<float> &wpca16T,
               const std::vector<float> &waxesT, const std::vector<float> &amean, const std::vector<float> &astd,
               const std::string &trailing = {}) {
  std::ofstream out(path, std::ios::binary);
  const char magic[4] = {'S', 'M', 'I', 'N'};
  const uint32_t ver = 1;
  const uint32_t pcaDim = 16;
  const uint32_t verLen = static_cast<uint32_t>(basisVer.size());
  out.write(magic, 4);
  out.write(reinterpret_cast<const char *>(&ver), 4);
  out.write(reinterpret_cast<const char *>(&layer), 4);
  out.write(reinterpret_cast<const char *>(&hdim), 4);
  out.write(reinterpret_cast<const char *>(&pcaDim), 4);
  out.write(reinterpret_cast<const char *>(&numAxes), 4);
  out.write(reinterpret_cast<const char *>(&verLen), 4);
  out.write(basisVer.data(), static_cast<std::streamsize>(verLen));
  out.write(reinterpret_cast<const char *>(gmean.data()), static_cast<std::streamsize>(gmean.size() * sizeof(float)));
  out.write(reinterpret_cast<const char *>(wpca16T.data()), static_cast<std::streamsize>(wpca16T.size() * sizeof(float)));
  out.write(reinterpret_cast<const char *>(waxesT.data()), static_cast<std::streamsize>(waxesT.size() * sizeof(float)));
  out.write(reinterpret_cast<const char *>(amean.data()), static_cast<std::streamsize>(amean.size() * sizeof(float)));
  out.write(reinterpret_cast<const char *>(astd.data()), static_cast<std::streamsize>(astd.size() * sizeof(float)));
  if (!trailing.empty()) out.write(trailing.data(), static_cast<std::streamsize>(trailing.size()));
}

void runTests() {
  const auto tmpDir = std::filesystem::temp_directory_path() / "splash_samira_hooks_test";
  std::filesystem::create_directories(tmpDir);

  constexpr uint32_t kDim = 8;
  constexpr uint32_t kAxes = 5;
  std::vector<float> gmean(kDim, 1.0f);
  std::vector<float> wpca(16 * kDim, 0.0f);
  wpca[0] = 1.0f;
  std::vector<float> waxes(kAxes * kDim, 0.0f);
  for (uint32_t k = 0; k < kAxes; ++k) waxes[k * kDim + k] = 1.0f;
  std::vector<float> amean(kAxes, 0.0f);
  // Small valid std (1e-5f) that previously diverged between fp32 pre-scaled and fp64 aggregate
  std::vector<float> astd = {1e-5f, 1.0f, 1.0f, 1.0f, 1.0f};

  // 1. Valid load + exact single-row FP64 numerical parity between s_tokens[0] and s
  const auto validPath = tmpDir / "valid.bin";
  writeSmin(validPath, 20, kDim, kAxes, "nc_b20_v1_5pc", gmean, wpca, waxes, amean, astd);
  auto hook = InteroceptionHook::loadFromBinary(validPath, kDim);
  check(hook != nullptr, "valid SMIN must load");
  if (hook) {
    InteroceptionState st;
    st.inThink = true;
    std::vector<float> row = {1.00012f, 2.5f, 0.5f, 2.8f, 0.9f, 1.0f, 1.0f, 1.0f};
    hook->observeToken(st, row.data(), 100, 35);
    // Token 35 closes thinking and must not be counted
    hook->observeToken(st, row.data(), 35, 35);
    hook->observeToken(st, row.data(), 101, 35);
    check(st.thinkTokens == 1, "only 1 think token before kEndThink");
    check(!st.inThink, "inThink must turn false after kEndThink");
    const std::string json = hook->finalizeJson(st);
    check(json.find("\"layer\":20") != std::string::npos, "json has layer 20");
    check(json.find("\"basis\":\"nc_b20_v1_5pc\"") != std::string::npos, "json has basis");
    // Single-row s and s_tokens[0] must be identical
    const auto sPos = json.find("\"s\":[");
    const auto sEnd = json.find("],\"z16\"", sPos);
    const auto stPos = json.find("\"s_tokens\":[[");
    const auto stEnd = json.find("]]}", stPos);
    check(sPos != std::string::npos && stPos != std::string::npos, "json contains s and s_tokens");
    if (sPos != std::string::npos && stPos != std::string::npos) {
      const std::string sVal = json.substr(sPos + 5, sEnd - (sPos + 5));
      const std::string stVal = json.substr(stPos + 13, stEnd - (stPos + 13));
      check(sVal == stVal, "single-row s and s_tokens[0] must match bit-for-bit");
    }

    // stopsThinking=true closes thinking even for non-kEndThink token
    InteroceptionState st2;
    st2.inThink = true;
    hook->observeToken(st2, row.data(), 777, 35, true);
    check(st2.thinkTokens == 0 && !st2.inThink, "stopsThinking must close inThink without counting token");
  }

  // 2. Reject invalid UTF-8 / non-printable basis version
  const auto badUtf8 = tmpDir / "bad_utf8.bin";
  writeSmin(badUtf8, 20, kDim, kAxes, std::string("bad\xFFver", 7), gmean, wpca, waxes, amean, astd);
  check(InteroceptionHook::loadFromBinary(badUtf8, kDim) == nullptr, "invalid UTF-8 basis must be rejected");

  // 3. Reject layer == 0
  const auto badLayer0 = tmpDir / "layer0.bin";
  writeSmin(badLayer0, 0, kDim, kAxes, "nc_b20_v1_5pc", gmean, wpca, waxes, amean, astd);
  check(InteroceptionHook::loadFromBinary(badLayer0, kDim) == nullptr, "layer 0 must be rejected");

  // 4. Reject subnormal / tiny axis_std
  const auto badStd = tmpDir / "bad_std.bin";
  std::vector<float> tinyStd = {1e-39f, 1.0f, 1.0f, 1.0f, 1.0f};
  writeSmin(badStd, 20, kDim, kAxes, "nc_b20_v1_5pc", gmean, wpca, waxes, amean, tinyStd);
  check(InteroceptionHook::loadFromBinary(badStd, kDim) == nullptr, "subnormal axis_std must be rejected");

  // 5. Reject trailing bytes
  const auto badTrail = tmpDir / "trailing.bin";
  writeSmin(badTrail, 20, kDim, kAxes, "nc_b20_v1_5pc", gmean, wpca, waxes, amean, astd, "EXTRA");
  check(InteroceptionHook::loadFromBinary(badTrail, kDim) == nullptr, "trailing bytes must be rejected");

  std::filesystem::remove_all(tmpDir);
}

} // namespace

int main() {
  runTests();
  if (gFailures) {
    std::cerr << gFailures << " failure(s)\n";
    return 1;
  }
  std::cout << "samira hooks tests passed\n";
  return 0;
}
