#pragma once

// The startup planner of the parts of the weights that can stream from the
// SSD and of a spill-capable target's floors (RuntimeResources::create): it
// sizes the stores the model loads with, before it loads, and the engine's
// plan (EngineMemoryPlan) is made from what loaded.

#include "engine/MemoryPlan.hpp"
#include "model/ExpertChunkLayout.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace splash::engine {

// What the planner sizes the streamed stores and a spill-capable target's
// floors by, before the model loads (RuntimeResources::create), and what the
// engine's plan holds of them once it loaded.
struct StreamedMemoryInputs final {
  uint64_t hardBudgetBytes = 0;
  // Everything the plan holds besides the streamed parts, the arenas, the
  // lanes' state and KV: the weights that load, the reserves, the state
  // staging and the Neural Engine split.
  uint64_t fixedBytes = 0;
  // Included in fixedBytes and reclaimable while vision is idle.
  uint64_t visionBytes = 0;
  // The arenas of the model's geometry (model::plannedRuntimeMemory), which
  // its files give before it loads (model::plannedTargetGeometry), by what
  // streams, [experts][table]: a target whose routed experts stream runs its
  // prefill commands as groups, and one whose table streams stages its rows,
  // so streaming only grows them.
  std::array<std::array<uint64_t, 2>, 2> arenaBytes{};
  // The arenas of the geometry of a runtime whose K/V spills, by what
  // streams as arenaBytes (model::StreamedParts::kv): it runs prefill groups
  // and holds where its verifies' listed blocks are, so they are at least
  // arenaBytes'. A plan that spills takes them.
  std::array<std::array<uint64_t, 2>, 2> spillArenaBytes{};
  uint64_t laneStateBytes = 0;
  kv::Layout kvLayout;
  // The model's window (servedContextTokens), the context --max-context
  // asks for, zero for auto, and the one a relaunch keeps
  // (--relaunch-context), zero for a first start.
  uint32_t windowTokens = 0;
  uint32_t requestedContextTokens = 0;
  uint32_t relaunchContextTokens = 0;
  StreamedPart experts;
  StreamedPart table;
  // The row cache an automatic table takes at most
  // (model::StreamableWeights::tableShareBytes).
  uint64_t tableShareBytes = 0;
  // --sparse-kv-memory: the hot block cache's target, at least its floor;
  // none keeps it at its floor.
  std::optional<uint64_t> hotCacheBytes;
  // The block-sparse attention a target declares, none for a dense one.
  std::optional<model::SparseKvShape> sparseKv;
  // The SSD cache: whether it takes writes, its slots and the room active
  // KV may take of its volume (model::DiskBudget::activeLimitBytes).
  bool tierWritable = false;
  uint64_t kvSlotBytes = 0;
  uint64_t stateSlotBytes = 0;
  uint64_t activeLimitBytes = 0;
  // A cached state's bytes in memory (model::CompositeStateLayout::
  // cachedBytes), which the room for cached states is counted in.
  uint64_t cachedStateBytes = 0;
  // The pages of a prefill group's rows (model::kPrefillGroupChunks chunks).
  uint32_t groupPages = 0;
  // The runtime's lanes, whose floors the hot block cache holds at most and
  // whose states the SSD cache's room holds beside active KV.
  uint32_t lanes = model::ExecutionLimits::defaultLanes;
};

// The stores the plan streams the parts through, zero for a part that loads
// whole or a model without it, and a spill-capable target's plan. The
// routed experts' store reserves expertBytes. Its floor is expertFloorBytes
// for a fixed size and expertFloorShare of the reserved slots otherwise.
// The ledger grows it toward expertBytes + expertBorrowBytes as memory
// allows (MemoryGovernor::growToTargets).
struct StreamedMemoryPlan final {
  uint64_t expertBytes = 0;
  // Extra slots an automatic store can borrow while vision and spill
  // buffers are idle, up to 1/32 of the budget. Only expertBytes is reserved.
  uint64_t expertBorrowBytes = 0;
  uint64_t expertFloorBytes = 0;
  double expertFloorShare = model::kExpertFloorShare;
  uint64_t tableBytes = 0;
  // The room an automatic experts' store that streams leaves cached states
  // beside the K/V allowance (kvCachedStates), which the engine's plan keeps
  // from the K/V capacity (ModelMemoryFootprint::cachedStatesBytes).
  uint64_t cachedStatesBytes = 0;
  KvSpillPlan spill{};
};

// The share of the reservation an automatic store keeps as its floor.
// Where KV can spill it keeps the full reservation. Any slots above
// that floor borrow memory only until a request or the host needs it.
[[nodiscard]] constexpr double expertFloorShare(bool spills) noexcept {
  return spills ? 1.0 : model::kExpertFloorShare;
}

struct StreamedMemoryResult final {
  std::optional<StreamedMemoryPlan> plan;
  // Why nothing was planned, and when the floors exceed the budget, their
  // bytes.
  std::string error;
  uint64_t requiredBytes = 0;
};

// Plan from the hard budget alone (docs/server.md, Memory and context).
// Reserve fixed work, arenas, a lane, the KV runway, minimum or explicit
// stores and spill floors. Preserve up to 64K resident tokens, or a dense
// target's full requested context, rounding to KV extents. The PLE table
// takes at most its share. Experts load whole if they fit beside it and
// that context, otherwise the rest funds their store. Replan if streaming
// changes the arenas. Refuse undersized stores or floors that cannot fit.
[[nodiscard]] StreamedMemoryResult planStreamedMemory(const StreamedMemoryInputs &inputs);

} // namespace splash::engine
