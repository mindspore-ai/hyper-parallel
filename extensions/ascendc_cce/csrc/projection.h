#pragma once
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "config.h"
#include "cube.h"

using namespace AscendC;
namespace cce {
constexpr uint32_t R = M / 2;  // rows per vector core
constexpr uint32_t WIDTH = N / 8;
constexpr uint32_t READY = 5;
constexpr uint32_t FREE = 6;
// Unit flags let the matrix and fixpipe stages coordinate L0C ownership.
constexpr auto PROJECTION_CONFIG = GetMDLConfig(false, false, 0, false, false, false, true);

struct Rows {
  uint64_t start;
  uint32_t count;
};

// Each core owns a sequence of contiguous intervals in the flattened (M,N)
// grid. A round covers all groups. Short intervals keep fewer X tiles active
// at a time. owner indexes a unique pair of row statistics, group indexes the
// physical projection slots. first and limit count panels in this row tile.
struct Range {
  uint64_t pos, end, task;
  uint32_t tile, first, limit, owner;

  __aicore__ inline Range(const Shape &d, uint32_t group) {
    task = group;
    owner = group;
    pos = d.perGroup * group;
    end = pos + d.perGroup < d.total ? pos + d.perGroup : d.total;
  }

  __aicore__ inline bool next(const Shape &d) {
    // In a band, issue the same vocabulary range to neighboring
    // groups before advancing in V. Stats are still stored row-major.
    if (d.splits) {
      const uint32_t rows = d.total / d.panels;
      const uint32_t width = d.splitCount ? d.splitCount : d.splits;
      if (task >= uint64_t(rows) * width) return false;
      const uint32_t begin = task / (d.band * width) * d.band;
      const uint32_t count = rows - begin < d.band ? rows - begin : d.band;
      const uint32_t local = task - begin * width;
      const uint32_t segment = d.firstSplit + local / count;
      tile = d.firstTile + begin + local % count;
      owner = tile * d.splits + segment;
      first = uint64_t(d.panels) * segment / d.splits;
      limit = uint64_t(d.panels) * (segment + 1) / d.splits;
      task += d.groups;
      return true;
    }
    if (pos >= end) {
      owner += d.groups;
      pos = d.perGroup * owner;
      if (pos >= d.total) return false;
      end = pos + d.perGroup < d.total ? pos + d.perGroup : d.total;
    }
    tile = pos / d.panels;
    const uint64_t base = (uint64_t)tile * d.panels;
    first = pos - base;
    limit = end - base < d.panels ? end - base : d.panels;
    pos = base + limit;
    return true;
  }
};

// Do not let a tile straddle a sample boundary.
__aicore__ inline Rows locate(const Shape &d, uint32_t tile) {
  if (d.rowBlocks) {
    // Spread the compact sequence over a multiple of four row tiles.
    // Matrix boundaries are aligned to 16 rows except at the true end.
    const uint64_t start = (uint64_t)tile * d.rowBlocks / d.tilesPerBatch * 16;
    const uint64_t limit = (uint64_t)(tile + 1) * d.rowBlocks / d.tilesPerBatch * 16;
    return {start, (uint32_t)((limit < d.seq ? limit : d.seq) - start)};
  }
  const uint32_t offset = tile % d.tilesPerBatch * M;
  return {uint64_t(tile / d.tilesPerBatch) * d.seq + offset, d.seq - offset < M ? d.seq - offset : M};
}

__aicore__ inline AscendC::tiling::TCubeTiling mmTiling(uint32_t k, uint32_t m = M, uint32_t n = N) {
  // M x N FP32 L0C. Two K=64 L0 buffers, four K steps per L1 load.
  AscendC::tiling::TCubeTiling t{};
  t.usedCoreNum = 1;
  t.M = t.singleCoreM = t.baseM = m;
  t.N = t.singleCoreN = t.baseN = n;
  t.Ka = t.Kb = t.singleCoreK = k;
  t.baseK = 64;
  t.stepKa = t.stepKb = 4;
  t.depthA1 = t.depthB1 = 8;
  t.stepM = t.stepN = 1;
  t.dbL0A = t.dbL0B = 2;
  t.dbL0C = 1;
  return t;
}

// Each row tile owns an M x cachedCols region. Index by physical tile,
// including partial rows at every sample boundary.
__aicore__ inline uint64_t savedIndex(uint64_t tile, uint32_t col, uint32_t cachedCols) {
  return tile * M * cachedCols + (uint64_t)col * M;
}

__aicore__ inline void projectResident(GM_ADDR x, GM_ADDR w, GM_ADDR slots, const Shape &d, TPipe &pipe,
                                       GM_ADDR cache) {
  GlobalTensor<BF> hidden, weight, logits, saved;
  hidden.SetGlobalBuffer((__gm__ BF *)x);
  weight.SetGlobalBuffer((__gm__ BF *)w);
  logits.SetGlobalBuffer((__gm__ BF *)slots);
  if (cache != nullptr) saved.SetGlobalBuffer((__gm__ BF *)cache);
  ProjectionCube core;
  core.begin(pipe);
  const uint32_t group = GetBlockIdx();
  uint64_t step = 0;
  Range range(d, group);
  while (range.next(d)) {
    const Rows rows = locate(d, range.tile);
    for (uint32_t col = range.first * N; col < range.limit * N; col += N, ++step) {
      const uint32_t slot = step % SLOTS;
      core.compute(hidden[(d.packed ? uint64_t(range.tile - d.firstTile) * M : rows.start) * d.hidden],
                   weight[(uint64_t)col * d.hidden], d.hidden, col != range.first * N, d.packed,
                   d.vocab - col < N ? d.vocab - col : N, rows.count);
      // Compute into L0C while Vector is still consuming this GM slot.
      if (step >= SLOTS) CrossCoreWaitFlag(FREE + slot);
      if (col < d.cachedCols)
        core.store(saved[savedIndex(range.tile, col, d.cachedCols)]);
      else
        core.store(logits[(group * SLOTS + slot) * M * N]);
      CrossCoreSetFlag<2, PIPE_FIX>(READY);
    }
  }
  drainBanks();
  for (uint64_t k = step > SLOTS ? step - SLOTS : 0; k < step; ++k) CrossCoreWaitFlag(FREE + k % SLOTS);
}

__aicore__ inline void project(GM_ADDR x, GM_ADDR w, GM_ADDR slots, const Shape &d, TPipe &pipe,
                               GM_ADDR cache = nullptr) {
  if (M == 256 && !d.xPitch && !d.rowBlocks && d.hidden % 256 == 0 && d.hidden < 65536 &&
      (d.packed || fitsResidentTiles(d.seq, d.vocab))) {
    projectResident(x, w, slots, d, pipe, cache);
    return;
  }

  using In = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
  using Wt = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
  matmul::MatmulImpl<In, Wt, In, In, PROJECTION_CONFIG> mm;
  auto t = mmTiling(d.hidden);
  mm.Init(&t, &pipe);
  const uint32_t xPitch = d.xPitch ? d.xPitch : d.hidden;
  const uint32_t wPitch = d.wPitch ? d.wPitch : d.hidden;
  mm.SetOrgShape(M, N, xPitch, wPitch);
  GlobalTensor<bfloat16_t> hidden, weight, logits, saved;
  hidden.SetGlobalBuffer((__gm__ bfloat16_t *)x);
  weight.SetGlobalBuffer((__gm__ bfloat16_t *)w);
  logits.SetGlobalBuffer((__gm__ bfloat16_t *)slots);
  if (cache != nullptr) saved.SetGlobalBuffer((__gm__ bfloat16_t *)cache);
  const uint32_t group = GetBlockIdx();
  uint64_t step = 0;
  Range range(d, group);
  while (range.next(d)) {
    const Rows rows = locate(d, range.tile);
    for (uint32_t col = range.first * N; col < range.limit * N; col += N, ++step) {
      const uint32_t slot = step % SLOTS;
      if (step >= SLOTS) CrossCoreWaitFlag(FREE + slot);
      const uint32_t cols = d.vocab - col < N ? d.vocab - col : N;
      mm.SetSingleShape(rows.count, cols, d.hidden);
      mm.SetTensorA(hidden[rows.start * xPitch]);
      mm.SetTensorB(weight[uint64_t(col - d.firstCol) * wPitch], true);
      // Redirect Fixpipe itself. A retained tile never goes through a second GM copy.
      auto output =
        col < d.cachedCols ? saved[savedIndex(range.tile, col, d.cachedCols)] : logits[(group * SLOTS + slot) * M * N];
      mm.IterateAll<false>(output);
      CrossCoreSetFlag<2, PIPE_FIX>(READY);
    }
  }
  mm.End();
  // Both consumers acknowledge every slot, including the last partial tile.
  for (uint64_t k = step > SLOTS ? step - SLOTS : 0; k < step; ++k) CrossCoreWaitFlag(FREE + k % SLOTS);
}

template <HardEvent event>
__aicore__ inline void fence() {
  SetFlag<event>(EVENT_ID0);
  WaitFlag<event>(EVENT_ID0);
}

// Convert 64 rows at a time into 16-column strips within a 256-row tile.
// The extra UB block avoids a power-of-two source stride for Copy.
__aicore__ inline void packProjection(TPipe &pipe, GM_ADDR in, GM_ADDR out, uint32_t seq, uint32_t samples, uint32_t h,
                                      uint32_t lanes, uint32_t first = 0, uint32_t tiles = 0) {
  constexpr uint32_t height = 64, width = 256, pitch = width + 16;
  TBuf<TPosition::VECCALC> scratch;
  pipe.InitBuffer(scratch, height * (pitch + width) * 2);
  auto nd = scratch.Get<uint16_t>();
  auto nz = nd[height * pitch];
  GlobalTensor<uint16_t> src, dst;
  src.SetGlobalBuffer((__gm__ uint16_t *)in);
  dst.SetGlobalBuffer((__gm__ uint16_t *)out);
  const uint32_t cols = h / width;
  const uint32_t padded = (seq + M - 1) / M * M;
  const uint64_t count = (tiles ? uint64_t(tiles) * (M / height) : uint64_t(padded / height) * samples) * cols;
  for (uint64_t i = GetBlockIdx(); i < count; i += lanes) {
    const uint64_t row = i / cols * height;
    const uint32_t k = i % cols * width;
    const uint32_t sample = (row + uint64_t(first) * M) / padded;
    const uint32_t local = row + uint64_t(first) * M - uint64_t(sample) * padded;
    const uint64_t base = (row / M) * M * h + k * M + (row % M) * 16;
    const DataCopyParams scatter{width / 16, height, 0, M - height};
    if (local >= seq) {
      Duplicate(nz, uint16_t(0), height * width);
      fence<HardEvent::V_MTE3>();
      DataCopy(dst[base], nz, scatter);
      fence<HardEvent::MTE3_V>();
      continue;
    }
    const uint32_t live = seq - local < height ? seq - local : height;
    if (live < height) {
      Duplicate(nd, uint16_t(0), height * pitch);
      fence<HardEvent::V_MTE2>();
    }
    DataCopy(nd, src[(uint64_t(sample) * seq + local) * h + k],
             DataCopyParams{static_cast<uint16_t>(live), width / 16, uint16_t((h - width) / 16), 1});
    fence<HardEvent::MTE2_V>();
#pragma unroll
    for (uint32_t r = 0; r < height; r += 8) {
      Copy(nz[r * 16], nd[r * pitch], uint64_t(128), width / 16, CopyRepeatParams{1, pitch / 16, height, 1});
    }
    fence<HardEvent::V_MTE3>();
    DataCopy(dst[base], nz, scatter);
    fence<HardEvent::MTE3_V>();
    fence<HardEvent::V_MTE2>();
  }
}

// Each lane copies complete logical rows. The GM pitch has holes but
// the Cube reads only the original K values. No arithmetic or rounding.
__aicore__ inline void stageOperand(LocalTensor<BF> tile, GM_ADDR in, GM_ADDR out, uint32_t rows, uint32_t h,
                                    uint32_t pitch, uint32_t lanes) {
  GlobalTensor<BF> src, dst;
  src.SetGlobalBuffer((__gm__ BF *)in);
  dst.SetGlobalBuffer((__gm__ BF *)out);
  // Odd strides can misalign every source row, including full pieces.
  // Copy exact byte counts in both directions. The UB padding never
  // reaches the next row or another owner of the gradient workspace.
  if (h % 16) {
    for (uint32_t row = GetBlockIdx(); row < rows; row += lanes) {
      for (uint32_t col = 0; col < h; col += PACK_ELEMENTS) {
        const uint32_t n = h - col < PACK_ELEMENTS ? h - col : PACK_ELEMENTS;
        DataCopyExtParams bytes{1, n * 2, 0, 0, 0};
        DataCopyPad(tile, src[uint64_t(row) * h + col], bytes, DataCopyPadExtParams<BF>{});
        fence<HardEvent::MTE2_MTE3>();
        DataCopyPad(dst[uint64_t(row) * pitch + col], tile, bytes);
        fence<HardEvent::MTE3_MTE2>();
      }
    }
    return;
  }
  // A long aligned row cannot occupy a single UB slot.
  if (h > PACK_ELEMENTS) {
    for (uint32_t row = GetBlockIdx(); row < rows; row += lanes) {
      for (uint32_t col = 0; col < h; col += PACK_ELEMENTS) {
        const uint32_t count = h - col < PACK_ELEMENTS ? h - col : PACK_ELEMENTS;
        DataCopy(tile, src[uint64_t(row) * h + col], count);
        fence<HardEvent::MTE2_MTE3>();
        DataCopy(dst[uint64_t(row) * pitch + col], tile, count);
        fence<HardEvent::MTE3_MTE2>();
      }
    }
    return;
  }
  const uint32_t batch = PACK_ELEMENTS / h;
  for (uint32_t row = GetBlockIdx() * batch; row < rows; row += lanes * batch) {
    const uint16_t count = rows - row < batch ? rows - row : batch;
    DataCopy(tile, src[uint64_t(row) * h], count * h);
    fence<HardEvent::MTE2_MTE3>();
    DataCopyParams copy{count, uint16_t(h / 16), 0, uint16_t((pitch - h) / 16)};
    DataCopy(dst[uint64_t(row) * pitch], tile, copy);
    fence<HardEvent::MTE3_MTE2>();
  }
}

// The prefix map is one-based. Zero denotes an ignored row. Consecutive
// source rows are assigned to consecutive lanes. Each packed row has one
// writer. Split rows wider than the UB tile and copy the exact tail bytes.
__aicore__ inline void packRows(TPipe &pipe, GM_ADDR map, uint32_t srcRows, uint32_t rows, uint32_t width,
                                uint32_t lanes, GM_ADDR srcX, GM_ADDR srcY, GM_ADDR dstX, GM_ADDR dstY,
                                uint32_t pitch = 0) {
  GlobalTensor<int32_t> offsets;
  GlobalTensor<bfloat16_t> x, packed;
  GlobalTensor<int64_t> y, labels;
  offsets.SetGlobalBuffer((__gm__ int32_t *)map);
  x.SetGlobalBuffer((__gm__ bfloat16_t *)srcX);
  packed.SetGlobalBuffer((__gm__ bfloat16_t *)dstX);
  y.SetGlobalBuffer((__gm__ int64_t *)srcY);
  labels.SetGlobalBuffer((__gm__ int64_t *)dstY);
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, SCALE_TILE * 2 + 32);
  auto row = storage.Get<bfloat16_t>();
  auto label = storage.Get<int64_t>()[SCALE_TILE / 4];
  DataCopyExtParams scalar{1, 8, 0, 0, 0};
  for (uint32_t r = GetBlockIdx(); r < srcRows; r += lanes) {
    const uint32_t index = (uint32_t)offsets.GetValue(r) - 1;
    if (index >= rows) continue;
    for (uint32_t col = 0; col < width; col += SCALE_TILE) {
      const auto n = width - col < SCALE_TILE ? width - col : SCALE_TILE;
      const DataCopyExtParams bytes{1, n * 2, 0, 0, 0};
      DataCopyPad(row, x[uint64_t(r) * width + col], bytes, DataCopyPadExtParams<bfloat16_t>{});
      fence<HardEvent::MTE2_MTE3>();
      DataCopyPad(packed[uint64_t(index) * (pitch ? pitch : width) + col], row, bytes);
      fence<HardEvent::MTE3_MTE2>();
    }
    DataCopyPad(label, y[r], scalar, DataCopyPadExtParams<int64_t>{});
    fence<HardEvent::MTE2_MTE3>();
    DataCopyPad(labels[index], label, scalar);
    fence<HardEvent::MTE3_MTE2>();
  }
}

__aicore__ inline Rows laneRows(const Shape &d, uint32_t tile, uint32_t first) {
  Rows rows = locate(d, tile);
  rows.start += first;
  rows.count = rows.count > first ? rows.count - first : 0;
  if (rows.count > R) rows.count = R;
  return rows;
}

}  // namespace cce
