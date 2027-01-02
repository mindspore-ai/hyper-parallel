#pragma once
#include "config.h"

namespace cce {
// A full W slab divides evenly among the groups. A single panel per
// group can share W across six live rows without a second panel in flight.
inline uint32_t recomputeBand(uint32_t tokens, uint32_t hidden, uint32_t stripe, uint32_t groups, uint64_t l2Bytes) {
  if (M != 256 || !groups || !l2Bytes || !stripe || stripe % (N * groups)) return 0;
  const bool single = stripe == N * groups;
  const uint64_t limit = single ? l2Bytes / 3 * 2 : l2Bytes / 2;
  const uint32_t target = single ? 6 : 8;
  const uint32_t band = 2ULL * M * hidden * target <= limit ? target : 4;
  if (tokens < band * M) return 0;
  const uint64_t rows = 2ULL * M * hidden * band;
  const uint64_t workingSet = 2ULL * (uint64_t(stripe) + tokens) * hidden;
  return rows <= limit && workingSet > l2Bytes ? band : 0;
}
}  // namespace cce
