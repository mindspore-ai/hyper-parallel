#pragma once
#include <algorithm>
#include <numeric>
#include "config.h"

namespace cce {

// Project contiguous intervals in rounds. Reserve a fraction of the reported
// L2 for active X rows, leaving space for the streaming weights and outputs.
// Prefer equal intervals at the original maximum number of panels per core.
inline uint64_t projectionInterval(uint64_t tiles, uint64_t panels, uint32_t hidden, uint32_t groups,
                                   uint64_t l2Bytes) {
  const uint64_t work = (tiles * panels + groups - 1) / groups;
  if (M != 256 || !l2Bytes || panels < groups) return work;
  const uint64_t capacity = l2Bytes / 6 / (2ULL * M * hidden);
  uint32_t window = 4;
  while (window * 2 <= groups && window * 2 <= capacity) window *= 2;
  // Bound partial reductions and amortize row setup over at least 8 panels.
  const uint32_t rounds = std::min<uint64_t>({32, tiles / window, work / 8});
  // Split whole row tiles as well as work. A fractional row per round
  // shifts the W start by a fraction of the vocabulary on every round.
  // With whole rows, only the final group padding can shift the start.
  for (uint32_t r = rounds; r > 1; --r)
    if (tiles % r == 0 && work % r == 0) return work / r;
  // Coprime row and work counts can force an oversized single round.
  // Permit one extra panel on the busiest group, without splitting rows
  // fractionally across rounds. Range still clips every run at total.
  for (uint32_t r = rounds; r > 1; --r)
    if (tiles % r == 0 && (work + 1) % r == 0) return (work + 1) / r;
  return work;
}

// Neighboring Cube groups stream the same W range across a band of X tiles.
// The merge stores only max, sum and target per row and range, never logits.
struct ProjectionGrid {
  uint32_t splits, band;
};

// Rectangular partition candidates. Each wave touches a band of X and
// several synchronized W ranges. Account for both before choosing splits.
inline ProjectionGrid shortProjectionGrid(uint64_t tiles, uint64_t panels, uint32_t hidden, uint32_t groups,
                                          uint64_t l2) {
  if (tiles < 4) return {};
  const uint64_t weights = 2ULL * hidden * panels * N;
  const uint64_t row = 2ULL * hidden * M;
  const uint64_t entry = 3ULL * M * sizeof(float);
  const uint64_t budget = std::min<uint64_t>({128, panels, l2 / 16 / entry / tiles});
  const uint64_t maxRows = std::min<uint64_t>({tiles, groups, (l2 / 3 * 2) / row});
  if (weights < l2 || maxRows < 4 || budget < 2) return {};
  const uint64_t ideal = (tiles * panels + groups - 1) / groups;
  // Reject a final wave costing more than 1/32 extra panel work.
  // Score in units of 1/256 of a panel. A split contributes a write,
  // a later merge and one range prologue. Use a soft pressure cost up to L2
  // capacity and a steeper penalty for rereading evicted panels.
  uint64_t best = UINT64_MAX;
  ProjectionGrid result{};
  for (uint64_t splits = 2; splits <= budget; ++splits) {
    const uint64_t steps = (tiles * splits + groups - 1) / groups;
    const uint64_t width = (panels + splits - 1) / splits;
    const uint64_t critical = steps * width;
    if (critical > ideal + ideal / 32) continue;
    for (uint64_t b = 4; b <= maxRows; ++b) {
      const uint64_t columns = (groups + b - 1) / b;
      const uint64_t live = b * row + 2ULL * columns * width * N * hidden;
      const uint64_t excess = live > l2 ? live - l2 : 0;
      const uint64_t reload = 256 * excess / l2 + 64 * live / l2;
      const uint64_t score = critical * (256 + reload) + 48 * steps;
      if (score < best) {
        best = score;
        result = {static_cast<uint32_t>(splits), static_cast<uint32_t>(b)};
      }
    }
  }
  return result;
}

inline ProjectionGrid projectionGrid(uint64_t tiles, uint64_t panels, uint32_t hidden, uint32_t groups,
                                     uint64_t l2Bytes, bool extended = false) {
  if (M != 256 || !l2Bytes || !hidden || groups < 8 || panels < groups) return {};
  uint32_t wave = 8;
  while (wave <= groups / 2) wave *= 2;
  if (tiles < wave) {
    if (!extended || tiles < 4) return {};
    // Keep the existing long-range schedule for large vocabularies.
    if (panels < 8ULL * groups) return shortProjectionGrid(tiles, panels, hidden, groups, l2Bytes);
  }
  const uint64_t rowCapacity = l2Bytes / 2 / (2ULL * M * hidden);
  const uint64_t colCapacity = l2Bytes / 4 / (2ULL * N * hidden);
  // When an eight-row band exceeds the L2 budget, allow four rows
  // and a shorter W range. Keep the same workspace and balance limits.
  const uint32_t minPanels = extended ? 4 : 16;
  if (rowCapacity < (extended ? 4u : 8u) || colCapacity < minPanels) return {};
  const uint32_t run = colCapacity >= 32 ? 32 : std::min<uint64_t>(16, colCapacity);
  const uint64_t entryBytes = 3 * sizeof(float) * M;
  const uint64_t capacity = l2Bytes / 32 / entryBytes / tiles;
  // For large V even 64 ranges can leave more W panels per range than
  // twice the L2 target. Search finer grids before losing cross-row
  // reuse. Keep the L2/32 partials budget and cap the serial row merge.
  const uint64_t maxSplits = std::min<uint64_t>({extended ? 256u : 64u, capacity, panels});
  const uint64_t target = std::min(maxSplits, (panels + run - 1) / run);
  if (target < 2 && !extended) return {};

  // Keep the band in L2. If a band occupies an integral number of
  // waves, every group fetches the same W panel at once. Stagger
  // those accesses by using a smaller power-of-two band.
  uint32_t band = (rowCapacity < 8 || tiles < 8) ? 4 : 8;
  const uint64_t limit = tiles % groups ? tiles : groups - 1;
  while (band <= std::min(rowCapacity, limit) / 2) band *= 2;
  if (tiles % groups && tiles <= rowCapacity) band = static_cast<uint32_t>(tiles);

  // Bound imbalance even if all long ranges land on the same core.
  // A few extra splits often eliminate a poorly occupied last wave.
  const uint64_t ideal = (tiles * panels + groups - 1) / groups;
  auto balanced = [&](uint64_t splits) {
    const uint64_t waves = (tiles * splits + groups - 1) / groups;
    const uint64_t longest = waves * ((panels + splits - 1) / splits);
    return longest <= ideal + ideal / 32;
  };
  // If two six-row bands no longer fit together in half the L2,
  // prefer short runs. For G groups, B live rows and R panels per
  // range, the active input footprint scales like M*B + N*G*R/B.
  // On A2, R=3 gives B near 6. Reserve at least one third of L2
  // for W and outputs. Bound both the serial merge and its workspace.
  if (extended && rowCapacity <= 12 && tiles >= 6) {
    const uint64_t limitRows = (l2Bytes / 3 * 2) / (2ULL * M * hidden);
    const uint32_t live = std::min<uint64_t>(6, limitRows);
    // Long aligned rows can use narrow ranges even for large V.
    // Keep the same L2/16 bound on the partial reductions.
    const bool packedBand = hidden % M == 0 && hidden < 65536 && 2ULL * M * hidden * live >= l2Bytes / 3;
    const uint64_t budget = std::min<uint64_t>(packedBand ? 512 : 128, l2Bytes / 16 / entryBytes / tiles);
    if (live >= 4 && budget >= 2) {
      const uint64_t width = std::max<uint64_t>(3, (panels + budget - 1) / budget);
      const uint64_t parts = (panels + width - 1) / width;
      if (parts >= 2 && balanced(parts)) return {static_cast<uint32_t>(parts), live};
    }
  }
  if (target < 2) return {};
  for (uint64_t splits = target; splits <= maxSplits && splits <= 2 * target; ++splits)
    if (balanced(splits)) return {static_cast<uint32_t>(splits), band};
  if (!extended) return {};
  // If the workspace limit rules out finer splits, try coarser ones.
  // Bound the longest range by twice the original panel target.
  const uint64_t lower = std::max<uint64_t>(2, (panels + 2 * run - 1) / (2 * run));
  for (uint64_t splits = target - 1; splits >= lower; --splits)
    if (balanced(splits)) return {static_cast<uint32_t>(splits), band};
  return {};
}

// NZ is profitable for periodic 32 KiB BF16 row strides or when a
// six-row reuse band fills half of L2. With a bounded forward window
// we can start at one third. Keep recomputation's dW storage unchanged.
inline bool usePackedX(uint32_t seq, uint32_t hidden, uint32_t vocab, uint32_t groups, uint64_t l2Bytes,
                       bool windowed = false) {
  if (M != 256 || !groups || !l2Bytes || seq < 6 * M || !hidden || hidden >= 65536 || hidden % 256 ||
      vocab < 4ULL * groups * N)
    return false;
  const uint64_t stride = 2ULL * hidden;
  return stride % (32 * 1024) == 0 || 6 * M * stride >= l2Bytes / (windowed ? 3 : 2);
}

// Recycle a single band of packed X in forward. A rectangular grid
// gives each row tile its own statistics regardless of the window.
inline uint32_t packWindow(uint64_t tiles, uint32_t splits) {
  constexpr uint32_t band = 6;
  return splits && tiles > band ? band : 0;
}

// Scratch starts at the first dW slab that cannot use the packed X.
// No conversion for a single available slab: the last reader must be
// separated from its first writer and the conversion must be amortized.
inline uint32_t packedSlabs(uint32_t tokens, uint32_t hidden, uint32_t vocab, uint32_t stripe, uint32_t groups,
                            uint64_t l2Bytes) {
  if (!stripe || stripe % N || !usePackedX(tokens, hidden, vocab, groups, l2Bytes)) return 0;
  const uint64_t rows = (uint64_t(tokens) + M - 1) / M * M;
  const uint32_t count = vocab > rows ? (vocab - rows) / stripe : 0;
  return count >= 2 ? count : 0;
}

// A2 ND rows with a non-panel-aligned stride can leave Cube waiting
// for both operands. Change only the physical leading dimension. The
// logical K remains hidden, so padding is never read by the GEMM.
// Round only within the 16-bit ND stride limit, even for multi-piece rows.
inline uint32_t projectionPitch(uint32_t tokens, uint32_t hidden, uint32_t vocab) {
  // Require a second row tile to reuse W. Limit expansion to 1/8 of H
  // on short inputs and on rows that need byte-granular DMA.
  if (M != 256 || tokens <= M || vocab < 8 * N || hidden < N || hidden > 65536 - M || hidden % N == 0) return 0;
  const uint32_t pitch = (hidden + M - 1) / M * M;
  if ((tokens < 8 * M || hidden % 16) && 8 * (pitch - hidden) > hidden) return 0;
  return pitch;
}

// A compacted sequence is distributed over a multiple of four physical
// tiles on a 20-group device. The backward reader and budget must use
// exactly the same padded layout as forward.
inline int64_t rowTiles(int64_t tiles, bool compact, uint32_t groups) {
  return compact && groups == 20 && tiles >= 8 ? (tiles + 3) / 4 * 4 : tiles;
}

// Keep the physical cache no larger than the dense layout. If balancing
// removes no forward tile, charge only the two gradient GEMMs against
// a tile of work across all four products. Each uses the true row count.
inline bool compactSavesWork(int64_t batch, int64_t seq, uint32_t hidden, uint32_t vocab, int64_t active,
                             uint32_t groups) {
  if (hidden % 16 && !projectionPitch(batch * seq, hidden, vocab)) return false;
  const auto dense = batch * ((seq + M - 1) / M);
  const auto packed = rowTiles((active + M - 1) / M, true, groups);
  return packed < dense || (packed == dense && batch * seq - active >= 2 * M);
}

struct WeightWindow {
  uint32_t count;  // Consecutive vocabulary splits per pass.
  uint32_t rows;   // Maximum BF16 weight rows in the scratch buffer.
};

// Stage a bounded range of long ND rows. Each row tile has a unique
// statistics slot per split, so no online state crosses a window boundary.
// Only stream W in windows when it exceeds the reported L2 capacity.
inline WeightWindow weightWindow(ProjectionGrid &grid, uint64_t tiles, uint32_t panels, uint32_t pitch, uint32_t groups,
                                 uint64_t l2) {
  if (!tiles || !panels || !pitch || !groups || !l2) return {};
  const uint64_t capacity = l2 / (2ULL * pitch * N);
  if (!capacity || panels <= capacity) return {};
  if (!grid.splits && capacity >= 4) {
    const uint64_t budget = l2 / 16 / (3 * M * sizeof(float)) / tiles;
    const uint64_t parts = std::min<uint64_t>(budget, (panels + 3ULL) / 4);
    if (parts > 1 && capacity * parts >= panels) grid = {static_cast<uint32_t>(parts), 4};
  }
  if (capacity * grid.splits < panels) return {};
  // Windowing an otherwise balanced grid may leave most cores idle.
  // The smallest complete wave needs groups / gcd(groups, tiles)
  // splits. Keep every pass within L2 and bound the partial statistics.
  if (tiles * (capacity * grid.splits / panels) < groups) {
    const uint64_t wave = groups / std::gcd(uint64_t(groups), tiles);
    const uint64_t passes = (panels + capacity - 1) / capacity;
    const uint64_t budget = l2 / 16 / (3 * M * sizeof(float)) / tiles;
    if (wave * passes <= panels && wave * passes <= budget) grid.splits = static_cast<uint32_t>(wave * passes);
  }
  // Prefer complete waves without shrinking a pass by more than half.
  const uint32_t limit = capacity * grid.splits / panels;
  uint32_t count = limit;
  for (uint32_t b = limit; 2ULL * b >= limit; --b) {
    if (tiles * b % groups == 0) {
      count = b;
      break;
    }
  }
  // Offsets are floored independently at both ends. Charge the
  // ceiling of the span, including a partial last panel.
  const uint64_t width = (uint64_t(panels) * count + grid.splits - 1) / grid.splits;
  return {count, static_cast<uint32_t>(width * N)};
}

// Reclaim only output storage with a provably disjoint lifetime. The dZ
// allocation is sized for the widest physical row, including its padding.
// Even when a full W slab cannot fit in dX, a short final one might fit.
inline void planStaging(GradPlan &plan, uint32_t tokens, uint32_t hidden, uint32_t vocab, uint32_t stripe,
                        bool compact = false) {
  const uint32_t pitch = projectionPitch(tokens, hidden, vocab);
  plan.pitch = pitch;
  // Align Fixpipe's FP32 stores as well as the staged inputs. Limit
  // padding to 1/8 of the accumulator and less than M floats per row.
  plan.accPitch = pitch && 8 * (pitch - hidden) <= hidden ? pitch : 0;
  plan.borrowSlab = 0;
  plan.dxWeightRows = plan.stageSlabs = 0;
  if (!pitch || !stripe) return;
  if (!compact && hidden > PACK_ELEMENTS && plan.dzCapacity < hidden) {
    const uint64_t spare = uint64_t(tokens) * (hidden - plan.dzCapacity);
    plan.dxWeightRows = std::min<uint64_t>(stripe, spare / pitch);
  }

  // dW stores X once. Reserve space for W here only when the dX
  // suffix cannot hold all rows of a full slab.
  const uint64_t rows = uint64_t(tokens) + (plan.dxWeightRows < stripe ? stripe : 0);
  const uint64_t capacity = uint64_t(vocab) * hidden;
  if (capacity >= rows * pitch) {
    plan.stageSlabs = (capacity - rows * pitch) / (uint64_t(stripe) * hidden);
    // At step stageSlabs this space still contains X and one W
    // slab. Its first writer is dW, after dX retires the W reads.
    plan.borrowSlab = plan.dxWeightRows < stripe;
  }
}

// A saved projection still needs aligned W for dX and X for dW.
// The second dZ buffer and the staged operands share the unwritten dW
// suffix. Choose a single owner before computing any device addresses.
inline void planCachedStaging(GradPlan &plan, uint32_t tokens, uint32_t hidden, uint32_t vocab, uint32_t stripe) {
  if (hidden <= PACK_ELEMENTS) return;
  planStaging(plan, tokens, hidden, vocab, stripe);
  if (plan.dxWeightRows || plan.stageSlabs) plan.overlapSlabs = 0;
}

// Solve T*(H-J) >= J*pitch for a panel-aligned J in the dX suffix.
// The dW suffix eventually runs out, even when the first slabs fit.
// Budget extra FP32 accumulator passes against the exposed W panels.
inline uint32_t stagingStripe(uint32_t tokens, uint32_t hidden, uint32_t vocab, uint32_t stripe,
                              uint32_t cachedCols = 0) {
  if (!stripe || hidden <= PACK_ELEMENTS || cachedCols >= vocab) return stripe;
  const uint64_t pitch = projectionPitch(tokens, hidden, vocab);
  if (!pitch) return stripe;
  const uint64_t fit = uint64_t(tokens) * hidden / (tokens + pitch) / N * N;
  if (!fit || fit >= stripe) return stripe;
  const uint64_t capacity = uint64_t(vocab) * hidden;
  const uint64_t reserve = (uint64_t(tokens) + stripe) * pitch;
  const uint64_t staged = capacity > reserve ? (capacity - reserve) / (uint64_t(stripe) * hidden) : 0;
  if (cachedCols && staged) return stripe;
  const uint64_t minimum = (vocab + fit - 1) / fit;
  const uint64_t current = (uint64_t(vocab) + stripe - 1) / stripe;
  uint64_t width = ((vocab + minimum - 1) / minimum + N - 1) / N * N;
  if (cachedCols) {
    // The saved prefix is a sequence of physical N-column panels.
    // A slab must be entirely saved or entirely recomputed. Pick the
    // largest fitting divisor, keeping the allocation and its end fixed.
    width = fit;
    while (width && cachedCols % width) width -= N;
    if (!width) return stripe;
  }
  const uint64_t count = (vocab + width - 1) / width;
  const uint64_t extra = (count - current) * tokens;
  if (cachedCols) return extra <= vocab ? static_cast<uint32_t>(width) : stripe;
  // One extra slab reads and writes 4*T*H bytes. Reprojection and
  // dX each request a BF16 W panel per row tile. Count only slabs
  // without existing aligned storage, including a possible short tail.
  const uint64_t tail = vocab % stripe;
  const uint64_t padded = (uint64_t(stripe) + N - 1) / N * N;
  const uint64_t available = padded < hidden ? uint64_t(tokens) * (hidden - padded) / pitch : 0;
  const uint64_t exposed = vocab - staged * stripe - (tail <= available ? tail : 0);
  const uint64_t requests = exposed * ((uint64_t(tokens) + M - 1) / M);
  if (extra > 2ULL * vocab || (2 * extra > requests && (staged || extra > vocab))) return stripe;
  return static_cast<uint32_t>(width);
}

// Scatter directly into NZ when a single panel per group encounters
// periodic 8 KiB row strides, or when the row spans several UB transfers.
// Each scatter row occupies an integral number of BF16 blocks.
inline bool useNZGrad(uint32_t t, uint32_t h, uint32_t j, uint32_t groups) {
  if (M != 256 || !groups || t < 6 * M || t >= 65536 || t % 16 || h % 16 || j % N) return false;
  const bool periodic = j == uint64_t(groups) * N && h % 4096 == 0;
  const bool unaligned = h > PACK_ELEMENTS && h % N && j >= uint64_t(groups) * N;
  return periodic || unaligned;
}

// The first r groups have one extra dX tile (cost J). Give those
// groups a shorter prefix of dW (cost T per tile), letting the others
// start a longer suffix while dX finishes. Only balance short grids.
inline void balanceGrad(GradPlan &plan, uint32_t tokens, uint32_t hidden, uint32_t stripe, uint32_t groups) {
  if (!plan.dx.wide || !plan.dw.wide || !groups || !tokens) return;
  const uint64_t x = uint64_t(tokens / N) * (hidden / M);
  const uint64_t w = uint64_t(stripe / N) * (hidden / M);
  const uint64_t r = x % groups;
  if (!r || x > 8ULL * groups || w > UINT32_MAX) return;
  const uint64_t other = groups - r;
  const uint64_t extra = other * stripe;
  // Solve J + q*T = (w - q*r)*T/(groups-r), then test both
  // neighbors because each group receives an integer number of tiles.
  const uint64_t lower = w * tokens > extra ? (w * tokens - extra) / (uint64_t(groups) * tokens) : 0;
  const uint64_t common = x / groups * stripe;
  const uint64_t base = common + stripe + (w + groups - 1) / groups * tokens;
  uint64_t best = base;
  for (uint64_t q : {lower, lower + 1}) {
    if (q * r > w) continue;
    const uint64_t tail = (w - q * r + other - 1) / other;
    const uint64_t cost = common + std::max(stripe + q * tokens, tail * tokens);
    if (cost < best && cost * 10 <= base * 9) {
      plan.extraGroups = r;
      plan.prefixTiles = q * r;
      best = cost;
    }
  }
}

inline GradPlan planGrad(uint32_t tokens, uint32_t hidden, uint32_t vocab, uint32_t stripe, uint32_t groups,
                         uint64_t l2Bytes, bool saved, bool optimize = true) {
  const auto perGroup = projectionInterval((tokens + M - 1) / M, (stripe + N - 1) / N, hidden, groups, l2Bytes);
  const bool fullPanels = M == 256 && stripe % N == 0 && hidden % M == 0;
  const bool aligned = fullPanels && tokens % N == 0;
  // Wide tiles sweep H before starting another dZ row panel. For dX
  // the reduction runs over J. A page-aligned BF16 stride can benefit
  // from the wider reads even beyond half L2. Reserve room for a band
  // of eight dZ row panels. When streaming, use an eight-row band to
  // share the current W panel, shifting concurrent reads across H.
  const uint64_t pitch = 2ULL * hidden;
  const bool page = optimize && M == 256 && l2Bytes && pitch % 4096 == 0;
  const bool conflict = page && pitch % (16 * 1024) == 0;
  const uint64_t weights = pitch * stripe;
  const uint64_t window = 2ULL * stripe * std::min(tokens, 8 * N);
  // SetSingleShape clips the last dX row tile and the dW reduction
  // independently. A partial row can use wide tiles without enabling
  // full-grid ownership or NZ stores. Avoid streaming W in this case.
  const bool wide = aligned || (optimize && fullPanels && tokens >= M && weights <= l2Bytes / 2);
  const bool wideX = wide && (weights <= l2Bytes / 2 || (page && weights + window <= l2Bytes));
  const ContractPlan dx{wideX, conflict && weights > l2Bytes / 2 ? 2u : 0u, 8u};

  // dW reduces T. A wide sweep must retain X and dZ together. With
  // large, periodically aligned row strides, narrow shifted panels
  // reduce simultaneous accesses to the same columns even if both fit.
  const uint64_t operands = 2ULL * tokens * (uint64_t(hidden) + stripe);
  const bool narrow = conflict && (pitch >= 32 * 1024 || pitch * tokens > l2Bytes / 2);
  const bool wideW = wide && !narrow && operands <= l2Bytes;
  // Two sweeps over a band with a two-panel rotation address up to
  // band dZ panels and 2 * band X panels. For long reductions this
  // displaces the next sweep from L2. Keep the narrow tile but share
  // each X panel across the band when two such windows no longer fit.
  constexpr uint32_t band = 8;
  const uint64_t rotated = 2ULL * tokens * band * (M + 2 * N);
  const bool shareX = aligned && groups >= 2 * band && stripe >= M * band && rotated > l2Bytes / 2;
  const ContractPlan dw{wideW, narrow && !shareX ? 2u : 0u, band};

  // With few dX tiles per core, a partial last wave can stall every group.
  // Borrow the suffix of dW for a second dZ slot only until its first writer.
  const uint64_t dxTiles = uint64_t(tokens / N) * (hidden / M);
  uint32_t overlap = 0;
  if (saved || (aligned && wideX && dxTiles <= 8ULL * groups)) {
    const uint64_t output = uint64_t(vocab) * hidden;
    const uint64_t scratch = uint64_t(tokens) * stripe;
    if (output >= scratch) overlap = static_cast<uint32_t>((output - scratch) / (uint64_t(stripe) * hidden));
  }
  GradPlan plan{perGroup, dx, dw, overlap, 0, 0, 0, 0, 0, 0, stripe, 0};
  if (M == 256 && optimize && !saved) {
    // Clipping to half the vocabulary can leave even the full
    // slabs unaligned. Use existing dX capacity, never grow dZ.
    const uint32_t rounded = (stripe + N - 1) / N * N;
    if (!overlap && rounded <= hidden) plan.dzCapacity = rounded;
    plan.nzGrad = useNZGrad(tokens, hidden, stripe, groups);
  }
  // When dZ consumes more than half of L2 and dZ + X stream past it,
  // both contractions benefit from contiguous reads of dZ panels. The
  // Vector producer writes NZ directly into the same BF16 slab. Its
  // scatter has a 16-bit stride, and only complete panels can use it.
  if (optimize && aligned && groups && l2Bytes && tokens >= 6 * M && tokens < 65536 &&
      2ULL * tokens * stripe > l2Bytes / 2 && operands > l2Bytes) {
    plan.nzGrad = 1;
    // Streaming dZ is contiguous along T in NZ. Keep a band of groups
    // reading the same X panel for dW. Use larger L1 transfers for dX
    // only when W still fits alongside the active dZ panels.
    if (shareX) {
      plan.dw.streamNZ = 1;
      // Model one band of dZ and the X panels touched by a wave,
      // including a partial X panel at the start. Reuse X across a
      // wider band only when its working set still fits in L2.
      // A large X with a periodic stride already concentrates reads
      // on the same columns. Keep the shorter band in that case.
      constexpr uint32_t rows = 2 * band;
      const uint64_t panels = (uint64_t(groups) + 2 * rows - 2) / rows;
      if (!narrow && stripe >= rows * N && 2ULL * tokens * (rows * N + panels * M) <= l2Bytes) plan.dw.band = rows;
      plan.dx.streamNZ = weights <= l2Bytes / 2 && stripe % 320 == 0;
    }
  }
  if (optimize && !saved && aligned) balanceGrad(plan, tokens, hidden, stripe, groups);
  return plan;
}

}  // namespace cce
