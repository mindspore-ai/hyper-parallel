#pragma once
#include <stdint.h>
namespace cce {
constexpr uint32_t SCALE_TILE = 8192;
#ifndef CCE_TILE_M
#define CCE_TILE_M 256
#endif
constexpr uint32_t M = CCE_TILE_M;
static_assert(M == 64 || M == 128 || M == 256, "supported M tiles: 64, 128, 256");
constexpr uint32_t N = M == 256 ? 128 : 256;
constexpr uint32_t SLOTS = 2;
constexpr uint32_t PACK_ELEMENTS = 16384;
struct Shape {
  uint32_t seq, hidden, vocab;
  uint32_t tilesPerBatch, panels, groups;
  uint64_t total, perGroup;
  int64_t ignore;
  uint32_t rowBlocks, cachedCols;
  uint32_t splits, band;
  uint32_t xPitch, wPitch;  // Zero selects the original contiguous operand.
  uint32_t packed;
  // W windows keep global statistics and cache indices. Only the
  // address inside the staged weight buffer is relative to firstCol.
  uint32_t firstSplit, splitCount, firstCol;
  uint32_t firstTile, window;  // Global tile offset and number of staged row tiles.
  uint32_t targetOnly = 0;     // TP merges target scores before normalization.
};

// The resident projection computes whole Cube tiles, but DMA reads only
// valid rows and columns. Match the grid planner's 1/32 work allowance.
#ifdef __CCE_AICORE__
__aicore__
#endif
  inline bool
  fitsResidentTiles(uint32_t rows, uint32_t cols) {
  const uint64_t useful = uint64_t(rows) * cols;
  const uint64_t padded = ((uint64_t(rows) + M - 1) / M * M) * ((uint64_t(cols) + N - 1) / N * N);
  return padded <= useful + useful / 32;
}

struct ContractPlan {
  uint32_t wide, shift, band;
  uint32_t streamNZ = 0;  // Large full slabs only. The final ND slab keeps its narrow tile.
};

struct ContractTile {
  uint32_t row, panel;
};

// With whole waves across H, every lane reads the same dZ rows while
// Vector writes the next slab. Spread the reads across the row band.
#ifdef __CCE_AICORE__
__aicore__
#endif
  inline bool
  spreadPrefetch(uint32_t hidden, uint32_t groups, bool prefetch) {
  return M == 256 && prefetch && groups && hidden % (uint64_t(M) * groups) == 0;
}

// Shared by the kernel and the host coverage checks. A band may end
// early, so use the live row count even when rotating H panels.
#ifdef __CCE_AICORE__
__aicore__
#endif
  inline ContractTile
  contractTile(uint64_t id, uint32_t tilesM, uint32_t tilesH, uint32_t band, uint32_t shift) {
  const uint64_t span = uint64_t(tilesH) * band;
  const uint32_t begin = id / span * band;
  const uint32_t count = tilesM - begin < band ? tilesM - begin : band;
  const uint64_t local = id % span;
  const uint32_t row = local % count;
  uint32_t panel = local / count;
  if (shift) panel = (panel + row * shift) % tilesH;
  if (band > 1 && ((begin / band) & 1)) panel = tilesH - 1 - panel;
  return {begin + row, panel};
}

struct GradPlan {
  uint64_t perGroup;
  ContractPlan dx, dw;
  uint32_t overlapSlabs, recomputeBand, pitch, stageSlabs, nzSlabs, extraGroups, prefixTiles;
  uint32_t dzCapacity, nzGrad;  // Elements per dZ row and full slab layout.
  uint32_t dxWeightRows = 0;    // Aligned W rows that fit after dZ in the future dX.
  uint32_t accPitch = 0;        // Optional FP32 stride, never a logical GEMM dimension.
  uint32_t borrowSlab = 0;      // Last W panel aliases its own future dW output.
};

struct GradShape {
  uint32_t tokens, hidden, vocab, stripe, groups;
  int64_t ignore;
  uint32_t sourceTokens, cachedCols;
  GradPlan plan;
  uint32_t cacheSeq, cacheRows;
  uint32_t keepAccumulator = 0;  // TP sums dX in FP32 before conversion.
};

}  // namespace cce
