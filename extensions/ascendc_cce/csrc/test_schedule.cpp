// Host-only checks. Build with c++ -std=c++17 -O2 test_schedule.cpp.
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
#include "schedule.h"
#include "recompute_grid.h"

namespace {
using namespace cce;
constexpr uint64_t MiB = 1ULL << 20;

void checkIntervals(uint64_t tiles, uint64_t panels, uint32_t h, uint32_t groups, uint64_t l2) {
  const uint64_t length = projectionInterval(tiles, panels, h, groups, l2);
  const uint64_t total = tiles * panels;
  assert(length);
  const auto work = (total + groups - 1) / groups;
  const auto rounds = (work + length - 1) / length;
  assert(rounds * length <= work + 1 && tiles % rounds == 0);
  if (rounds * length > work) {
    for (uint64_t i = 2; i <= rounds; ++i) assert(tiles % i || work % i);
  }
  const auto phaseDrift = length * groups - tiles / rounds * panels;
  assert(phaseDrift * rounds < 2 * groups);
  const auto intervals = (total + length - 1) / length;
  assert(intervals <= 32 * groups);
  uint64_t visited = 0, peak = 0;
  for (uint32_t group = 0; group < groups; ++group) {
    uint64_t work = 0;
    for (uint64_t i = group; i < intervals; i += groups) {
      const auto first = i * length;
      const auto end = std::min(first + length, total);
      work += end - first;
      if (end % panels) {
        const auto row = end / panels * panels;
        const auto owner = row / length;
        const auto last = (row + panels - 1) / length;
        assert(owner <= i && i < last && last < intervals);
        // Only the first interval touching a split row launches a
        // merge. Its partial is in slot 1, successors use slot 0.
        assert((row >= first) == (owner == i));
        if (owner == i) {
          assert(row < end && row + panels > end);
          assert(last * length < row + panels && (last + 1) * length >= row + panels);
        }
      }
    }
    peak = std::max(peak, work);
    visited += work;
  }
  assert(visited == total);
  assert(peak >= work && peak <= work + 1);
}

void checkGrid(uint64_t rows, uint64_t panels, uint32_t h, uint32_t groups, uint64_t l2, bool extended) {
  const auto [splits, band] = projectionGrid(rows, panels, h, groups, l2, extended);
  if (!splits) {
    assert(!band);
    return;
  }
  assert(M == 256 && groups >= 8 && splits >= 2 && splits <= (extended ? 512 : 64));
  assert(band >= (extended ? 4u : 8u) && band <= rows && 2ULL * M * h * band <= (extended ? l2 / 3 * 2 : l2 / 2));
  assert(rows * splits * 3 * M * sizeof(float) <= l2 / (extended ? 16 : 32));
  std::vector<bool> written(rows * splits);
  const auto ideal = (rows * panels + groups - 1) / groups;
  uint64_t total = 0;
  for (uint32_t group = 0; group < groups; ++group) {
    uint64_t work = 0;
    for (uint64_t i = group; i < rows * splits; i += groups) {
      // Range::next uses a potentially shorter final band. Check
      // one writer for every row/segment read by the merge.
      const uint64_t base = i / (band * splits) * band;
      const uint64_t count = std::min<uint64_t>(band, rows - base);
      const uint64_t local = i - base * splits;
      const uint64_t row = base + local % count;
      const uint64_t part = local / count;
      const uint64_t slot = row * splits + part;
      assert(row < rows && part < splits && !written.at(slot));
      written[slot] = true;
      const auto first = panels * part / splits;
      const auto end = panels * (part + 1) / splits;
      assert(first < end && end <= panels);
      work += end - first;
    }
    assert(work <= ideal + ideal / 32);
    total += work;
  }
  assert(total == rows * panels && std::all_of(written.begin(), written.end(), [](bool v) { return v; }));
}

void checkWeightWindow(uint64_t tiles, uint32_t panels, uint32_t pitch, uint32_t groups, uint64_t l2,
                       ProjectionGrid grid) {
  const auto original = grid;
  const auto w = weightWindow(grid, tiles, panels, pitch, groups, l2);
  if (!w.count) {
    assert(!w.rows && grid.splits == original.splits && grid.band == original.band);
    return;
  }
  assert(tiles && panels && groups && pitch && l2);
  assert(w.count < grid.splits && grid.splits <= panels && w.rows % N == 0);
  assert(2ULL * w.rows * pitch <= l2 && 2ULL * N * panels * pitch > l2);
  if (!original.splits) {
    assert(grid.band == 4 && tiles * grid.splits * 3 * M * sizeof(float) <= l2 / 16);
  } else {
    assert(grid.band == original.band);
    if (grid.splits != original.splits) {
      const uint64_t capacity = l2 / (2ULL * pitch * N);
      assert(tiles * (capacity * original.splits / panels) < groups);
      assert(tiles * w.count % groups == 0 && grid.splits % w.count == 0);
      assert(tiles * grid.splits * 3 * M * sizeof(float) <= l2 / 16);
    }
  }
  // Check both the global range and local scratch coordinates. Every
  // split must have one owner, including the shortened final window.
  uint64_t cursor = 0;
  for (uint64_t s = 0; s < grid.splits; s += w.count) {
    const uint64_t first = s * panels / grid.splits;
    assert(cursor == first);
    const auto stop = std::min<uint64_t>(grid.splits, s + w.count);
    for (auto part = s; part < stop; ++part) {
      assert(part * panels / grid.splits == cursor);
      const uint64_t next = (part + 1) * panels / grid.splits;
      assert(cursor < next && (next - first) * N <= w.rows);
      cursor = next;
    }
  }
  assert(cursor == panels);
}

void checkStaging(uint32_t t, uint32_t h, uint32_t v, uint32_t j) {
  const auto pitch = projectionPitch(t, h, v);
  const auto adjusted = stagingStripe(t, h, v, j);
  assert(adjusted && adjusted <= j);
  if (adjusted != j) {
    const uint64_t count = (v + adjusted - 1) / adjusted;
    const uint64_t original = (v + j - 1) / j;
    assert(pitch && h > PACK_ELEMENTS && adjusted % N == 0 && adjusted < h);
    assert(uint64_t(t) * (h - adjusted) >= uint64_t(adjusted) * pitch);
    assert(count >= original && (count - original) * t <= 2ULL * v);
    const uint64_t cap = uint64_t(v) * h;
    const uint64_t reserve = (uint64_t(t) + j) * pitch;
    if (cap >= reserve + uint64_t(j) * h || (count - original) * t > v) {
      const auto staged = cap > reserve ? (cap - reserve) / (uint64_t(j) * h) : 0;
      assert(2 * (count - original) * t <= (v - staged * j) * ((uint64_t(t) + M - 1) / M));
    }
  }
  assert(stagingStripe(t, h, v, j, v) == j);
  if (j % N == 0 && j <= v / 2) {
    const auto cols = v / 2 / j * j;
    const auto piece = stagingStripe(t, h, v, j, cols);
    assert(piece && piece <= j && piece % N == 0 && cols % piece == 0);
    if (piece < j) {
      assert(pitch && h > PACK_ELEMENTS && piece < h);
      assert(uint64_t(t) * (h - piece) >= uint64_t(piece) * pitch);
      const uint64_t extra = (v + piece - 1) / piece - (v + j - 1) / j;
      assert(extra * t <= v);
    }
  }
  auto cached = planGrad(t, h, v, j, 20, 192 * MiB, true);
  const auto overlap = cached.overlapSlabs;
  planCachedStaging(cached, t, h, v, j);
  if (cached.dxWeightRows || cached.stageSlabs) {
    assert(pitch && h > PACK_ELEMENTS && !cached.overlapSlabs && cached.pitch == pitch);
    assert(uint64_t(t) * cached.dzCapacity + uint64_t(cached.dxWeightRows) * pitch <= uint64_t(t) * h);
    if (cached.stageSlabs) {
      const uint64_t rows = uint64_t(t) + (cached.dxWeightRows < j ? j : 0);
      assert(uint64_t(cached.stageSlabs) * j * h + rows * pitch <= uint64_t(v) * h);
    }
  } else {
    assert(cached.overlapSlabs == overlap);
  }
  auto plan = planGrad(t, h, v, j, 20, 192 * MiB, false);
  planStaging(plan, t, h, v, j);
  const auto slabs = plan.stageSlabs;
  const auto inDX = plan.dxWeightRows;
  assert(plan.pitch == pitch);
  if (plan.accPitch) {
    assert(plan.accPitch == pitch && 8 * (pitch - h) <= h && pitch - h < M);
  }
  if (plan.borrowSlab) {
    assert(pitch && inDX < j && uint64_t(slabs + 1) * j <= v);
    assert(uint64_t(slabs) * j * h + (uint64_t(t) + j) * pitch <= uint64_t(v) * h);
  }
  if (!pitch) {
    assert(!slabs && !inDX);
    return;
  }
  assert(M == 256 && t > M && pitch < 65536 && pitch % M == 0 && pitch > h);
  if (h % 16 || t < 8 * M) assert(8 * (pitch - h) <= h);
  // A partial last DMA must fit in the same UB slot after padding.
  uint32_t end = 0;
  for (uint32_t col = 0; col < h; col += PACK_ELEMENTS) {
    const uint32_t count = std::min(h - col, PACK_ELEMENTS);
    assert(col == end && count && (count + 15) / 16 * 16 <= PACK_ELEMENTS && col + count <= h);
    assert(count % 16 == 0 || col + count == h);
    end += count;
  }
  assert(end == h);
  const uint64_t cap = uint64_t(v) * h;
  if (inDX) {
    assert(h > PACK_ELEMENTS && inDX <= j && pitch <= 2 * h);
    const uint64_t start = uint64_t(t) * plan.dzCapacity;
    const uint64_t size = uint64_t(t) * h;
    assert(start + uint64_t(inDX) * pitch <= size);
    if (inDX < j) assert(start + uint64_t(inDX + 1) * pitch > size);
    // Either a disjoint dW suffix holds X or step zero can use acc.
    if (!slabs) assert(uint64_t(t) * pitch <= 2 * size);
  } else {
    assert(h <= PACK_ELEMENTS || plan.dzCapacity >= h || uint64_t(t) * (h - plan.dzCapacity) < pitch);
  }
  const uint64_t scratch = (uint64_t(t) + (inDX < j ? j : 0)) * pitch;
  const uint64_t stripe = uint64_t(j) * h;
  if (slabs) {
    assert(slabs * stripe + scratch <= cap);
    assert(slabs * uint64_t(j) < v);
  }
  assert((slabs + 1) * stripe + scratch > cap);
}

void checkOwners(uint32_t tilesM, uint32_t tilesH, uint32_t groups, uint32_t band, uint32_t shift) {
  std::vector<uint8_t> writers(tilesM * tilesH);
  for (uint32_t core = 0; core < groups; ++core) {
    for (uint64_t id = core; id < writers.size(); id += groups) {
      const auto tile = contractTile(id, tilesM, tilesH, band, shift);
      assert(tile.row < tilesM && tile.panel < tilesH);
      assert(!writers.at(tile.row * tilesH + tile.panel)++);
    }
  }
  assert(std::all_of(writers.begin(), writers.end(), [](auto n) { return n == 1; }));
}

void checkStaging(uint32_t t, uint32_t h, uint32_t v, uint32_t j, uint32_t g, uint64_t l2) {
  const auto count = packedSlabs(t, h, v, j, g, l2);
  const uint64_t rows = (uint64_t(t) + M - 1) / M * M;
  if (!count) {
    assert(!usePackedX(t, h, v, g, l2) || !j || j % N || v < rows + 2ULL * j);
    return;
  }
  assert(M == 256 && t >= 1536 && j % N == 0 && g && l2);
  assert(h > 0 && h % 256 == 0 && h < 65536 && !projectionPitch(t, h, v));
  assert(count >= 2 && uint64_t(count) * j + rows <= v);
  assert((uint64_t(count) + 1) * j + rows > v);
}

void checkWindow(uint32_t samples, uint32_t seq, uint32_t splits, uint32_t band) {
  const uint32_t padded = (seq + M - 1) / M * M;
  const auto tiles = samples * (padded / M);
  const auto window = packWindow(tiles, splits);
  if (!window) {
    assert(!splits || tiles <= 6);
    return;
  }
  std::vector<bool> seen(tiles * splits);
  uint32_t rows = 0;
  for (uint32_t start = 0; start < tiles; start += window) {
    const auto count = std::min(window, tiles - start);
    for (uint32_t task = 0; task < count * splits; ++task) {
      const auto base = task / (band * splits) * band;
      const auto live = std::min(count - base, band);
      const auto index = task - base * splits;
      const auto tile = start + base + index % live;
      const auto owner = tile * splits + index / live;
      assert(tile - start < window && !seen.at(owner));
      seen[owner] = true;
    }
    for (uint32_t row = 0; row < count * M; row += 64) {
      const auto global = start * M + row;
      const auto sample = global / padded;
      const auto local = global % padded;
      assert(sample < samples);
      if (local >= seq) continue;
      assert(sample * seq + local == rows);
      rows += std::min(64u, seq - local);
    }
  }
  assert(rows == samples * seq);
  assert(std::all_of(seen.begin(), seen.end(), [](bool bit) { return bit; }));
}

void checkBalance(uint32_t t, uint32_t h, uint32_t j, uint32_t g, const GradPlan &p) {
  const auto r = p.extraGroups;
  if (!r) {
    assert(!p.prefixTiles);
    return;
  }
  assert(p.dx.wide && p.dw.wide && r < g);
  const uint64_t x = uint64_t(t / N) * (h / M);
  const uint64_t w = uint64_t(j / N) * (h / M);
  assert(r == x % g && p.prefixTiles % r == 0 && p.prefixTiles <= w);
  std::vector<unsigned> hits(w);
  uint64_t worst = 0;
  for (uint32_t group = 0; group < g; ++group) {
    const auto begin = group < r ? group : p.prefixTiles + group - r;
    const auto end = group < r ? p.prefixTiles : w;
    uint64_t cost = ((x + g - 1 - group) / g) * j;
    for (auto id = begin; id < end; id += group < r ? r : g - r) {
      ++hits.at(id);
      cost += t;
    }
    worst = std::max(worst, cost);
  }
  assert(std::all_of(hits.begin(), hits.end(), [](auto n) { return n == 1; }));
  const uint64_t base = (x + g - 1) / g * j + (w + g - 1) / g * t;
  assert(worst * 10 <= base * 9);
}

void checkSlabs(uint32_t t, uint32_t h, uint32_t v, uint32_t j, uint32_t groups, uint64_t l2, bool cached) {
  const auto plan = planGrad(t, h, v, j, groups, l2, cached);
  assert(plan.dzCapacity >= j && plan.dzCapacity <= std::max(j, h));
  if (plan.dzCapacity > j) {
    assert(!cached && !plan.overlapSlabs && plan.dzCapacity % N == 0);
    assert(plan.dzCapacity == (j + N - 1) / N * N);
  }
  if (plan.nzGrad) {
    assert(M == 256 && t % 16 == 0 && t >= 6 * M && t < 65536);
    if (cached) {
      assert(groups && l2 && t % N == 0 && h % M == 0);
      assert(2ULL * t * j > l2 / 2 && 2ULL * t * (uint64_t(j) + h) > l2);
    }
    assert(h % 16 == 0 && j % N == 0 && plan.dzCapacity == j);
  }
  if (plan.dx.wide || plan.dw.wide) {
    assert(M == 256 && h % M == 0 && j % N == 0);
    if (t % N) {
      assert(t >= M && 2ULL * j * h <= l2 / 2);
      assert(!plan.extraGroups && (cached || !plan.overlapSlabs));
    }
  }
  const bool conflict = M == 256 && l2 && (2ULL * h) % 16384 == 0;
  assert(plan.dx.shift == (conflict && 2ULL * j * h > l2 / 2 ? 2 : 0));
  const bool rotate = conflict && (2ULL * h >= 32768 || 2ULL * t * h > l2 / 2);
  const bool share =
    groups >= 16 && j >= 8 * M && t % N == 0 && h % M == 0 && j % N == 0 && 2ULL * t * 8 * (M + 2 * N) > l2 / 2;
  assert(plan.dw.shift == (rotate && !share ? 2 : 0));
  assert(plan.dx.band == 8);
  assert(!(plan.dw.wide && plan.dw.shift));
  if (plan.dw.band != 8) {
    assert(!rotate && plan.dw.streamNZ && plan.dw.band == 16 && j >= 16 * N);
    assert(2ULL * t * (16 * N + (uint64_t(groups) + 30) / 16 * M) <= l2);
  }
  if (plan.dw.streamNZ) {
    assert(plan.nzGrad && share && !plan.dw.shift && !plan.dw.wide);
    assert(2ULL * t * j > l2 / 2 && 2ULL * t * (uint64_t(h) + j) > l2);
    assert(!plan.extraGroups);
  }
  if (plan.dx.streamNZ) {
    assert(plan.dw.streamNZ && plan.dx.wide && j % 320 == 0 && 2ULL * j * h <= l2 / 2);
  }
  if (plan.dx.wide)
    assert(2ULL * j * h <= l2 / 2 || (2ULL * h % 4096 == 0 && 2ULL * j * (h + std::min(t, 8 * N)) <= l2));
  const auto base = planGrad(t, h, v, j, groups, l2, cached, false);
  assert(!base.nzGrad && base.dzCapacity == j);
  assert(!base.dx.streamNZ && !base.dw.streamNZ);
  assert(!base.dx.shift && !base.dw.shift && (!base.dx.wide || 2ULL * j * h <= l2 / 2));
  if (plan.dw.wide) assert(2ULL * t * (uint64_t(h) + j) <= l2);
  assert(!base.extraGroups && (!cached || !plan.extraGroups));
  checkBalance(t, h, j, groups, plan);
  checkStaging(t, h, v, j, groups, l2);
  const auto limit = plan.overlapSlabs;
  if (!limit) return;
  assert(cached || plan.dx.wide);
  const uint64_t slab = uint64_t(j) * h;
  const uint64_t spare = limit * slab;
  const uint64_t capacity = uint64_t(v) * h;
  assert(spare + uint64_t(t) * j <= capacity);
  assert(limit < (uint64_t(v) + j - 1) / j);
  // Advancing the cutoff even one slab would run past the dW allocation.
  assert(spare + slab + uint64_t(t) * j > capacity);
  if (cached) {
    // Only the next slab may be prepared. Its buffer must not touch
    // the current dW write, nor the previous dW being scaled.
    const uint64_t count = (uint64_t(v) + j - 1) / j;
    for (uint64_t i = 0; i + 1 < limit; ++i) {
      assert(i + 1 < count);
      assert((i + 1) * slab <= spare);
      assert((i + 2) * slab <= spare);
      assert(((i + 1) & 1) != (i & 1));
    }
  }
}
}  // namespace

int main() {
  for (uint32_t groups : {8u, 16u, 20u, 24u, 32u}) {
    for (uint32_t waves : {1u, 2u, 3u}) {
      const auto hidden = groups * cce::M * waves;
      assert(cce::spreadPrefetch(hidden, groups, true) == (cce::M == 256));
      assert(!cce::spreadPrefetch(hidden, groups, false));
      assert(!cce::spreadPrefetch(hidden - 1, groups, true));
      assert(!cce::spreadPrefetch(hidden + cce::M, groups, true));
    }
  }
  assert(!cce::spreadPrefetch(4096, 0, true));
  assert(fitsResidentTiles(32 * M, 32 * N));
  assert(fitsResidentTiles(32 * M - 1, 32 * N - 1));
  assert(!fitsResidentTiles(M + 1, 32 * N));
  assert(!fitsResidentTiles(32 * M, N + 1));
  assert(fitsResidentTiles(32 * M, 33 * N));
  assert(!fitsResidentTiles(31 * M + 1, 31 * N + 1));
  if (M == 256) {
    const auto tail = planGrad(4095, 7168, 163840, 5120, 20, 192 * MiB, false);
    assert(tail.dx.wide && tail.dw.wide && !tail.extraGroups && !tail.overlapSlabs && !tail.nzGrad);
    assert(!planGrad(4095, 7168, 163840, 5120, 20, 192 * MiB, false, false).dx.wide);
    assert(compactSavesWork(2, 2049, 4897, 128257, 2732, 20));
    assert(compactSavesWork(1, 4096, 12288, 131072, 1024, 20));
    assert(compactSavesWork(1, 3072, 5121, 151936, 2304, 20));
    assert(compactSavesWork(1, 3072, 9728, 151936, 2560, 20));
    assert(!compactSavesWork(1, 3072, 9728, 151936, 2561, 20));
    assert(!compactSavesWork(1, 2816, 9728, 151936, 2304, 20));
    assert(!compactSavesWork(1, 4907, 16400, 12103, 4618, 20));
    assert(compactSavesWork(1, 4907, 16400, 12103, 4618, 16));
    assert(!compactSavesWork(1, 1024, 513, 8193, 768, 20));
    for (bool cached : {false, true}) {
      auto plan = planGrad(4096, 17425, 155137, 5120, 20, 192 * MiB, cached);
      planStaging(plan, 4096, 17425, 155137, 5120, true);
      assert(!plan.dxWeightRows && plan.stageSlabs && plan.borrowSlab);
      assert(plan.accPitch == 17664);
      assert(uint64_t(plan.stageSlabs) * 5120 * 17425 + (4096 + 5120) * plan.pitch <= 155137ULL * 17425);
    }
  }
  for (uint32_t rows = 1; rows <= 65; ++rows)
    for (uint32_t panels = 1; panels <= 65; ++panels)
      for (uint32_t band : {1, 8, 16})
        for (uint32_t shift : {0, 2}) checkOwners(rows, panels, 20, band, shift);
  if (M == 256) {
    constexpr auto l2 = 192 * MiB;
    ProjectionGrid grid{};
    assert(!weightWindow(grid, 20, 24, 32768, 20, l2).count);
    assert(!weightWindow(grid, 20, 193, 32768, 20, 0).count);
    assert(!weightWindow(grid, 20, 193, 32768, 0, l2).count);
    assert(!weightWindow(grid, 20, 193, 0, 20, l2).count);
    assert(!grid.splits);
    const auto window = weightWindow(grid, 20, 193, 32768, 20, l2);
    assert(grid.splits == 49 && window.count == 6 && window.rows == 24 * N);
    checkWeightWindow(20, 193, 32768, 20, l2, {});
    checkWeightWindow(19, 193, 32768, 20, l2, grid);
    ProjectionGrid fragmented{5, 4};
    checkWeightWindow(4, 153, 18944, 20, l2, fragmented);
    const auto balanced = weightWindow(fragmented, 4, 153, 18944, 20, l2);
    assert(fragmented.splits == 20 && balanced.count == 5 && balanced.rows == 39 * N);
    assert(useNZGrad(1536, 32768, 2560, 20));
    assert(!useNZGrad(1537, 32768, 2560, 20));
    assert(!useNZGrad(65536, 32768, 2560, 20));
    assert(!useNZGrad(1536, 32768, 2559, 20));
    assert(useNZGrad(1552, 23744, 5120, 20));
    assert(!useNZGrad(1552, 16384, 5120, 20));
    for (bool cached : {false, true}) {
      constexpr uint64_t l2 = 192 * MiB;
      const auto packed = [=](uint32_t t, uint32_t h, uint32_t j, uint64_t bytes) {
        return planGrad(t, h, 131072, j, 20, bytes, cached).nzGrad;
      };
      // Exactly half of L2 for dZ, then the first complete panel beyond.
      assert(!packed(12288, 8192, 4096, l2));
      assert(packed(12288 + N, 8192, 4096, l2));
      // dZ alone exceeds half, but dZ + X still fit at the boundary.
      assert(!packed(16384, 2048, 4096, l2));
      assert(packed(16384 + N, 2048, 4096, l2));
      assert(!packed(32768, 8192, 5120, 0));
      assert(!packed(32767, 8192, 5120, l2));
      assert(!packed(32768, 8192, 5119, l2));
      assert(packed(65536 - N, 8192, 5120, l2));
      assert(!packed(65536, 8192, 5120, l2));
    }
    for (auto b : {1, 2, 3, 7})
      for (auto s : {1536, 1537, 1599, 1600, 1791, 1792, 2049, 4095, 65537})
        for (auto splits : {0, 2, 6, 17, 64, 121})
          for (auto band : {4, 6, 8, 16}) checkWindow(b, s, splits, band);
    for (auto v : {1, 127, 128, 129, 255, 256, 257, 1023, 4097, 5119, 5121, 8193, 10239}) {
      const auto plan = planGrad(4097, 8192, v, (v + 1) / 2, 20, l2, false);
      assert(plan.dzCapacity == ((v + 1) / 2 + N - 1) / N * N);
    }
    for (unsigned t : {1536, 1600, 1664, 1728, 1792, 3008}) {
      const auto rows = (t + M - 1) / M * M;
      assert(usePackedX(t, 16384, 10240, 20, l2));
      assert(!usePackedX(t, 16384, 10239, 20, l2));
      assert(!usePackedX(t, 16384, 10240, 20, 0));
      assert(usePackedX(t + 1, 32768, 10240, 20, l2));
      assert(!usePackedX(t, 65536, 10240, 20, l2));
      assert(!usePackedX(t, 32784, 10240, 20, l2));
      for (int tail : {-1, 0, 1}) {
        checkStaging(t, 32768, rows + 10240 + tail, 5120, 20, l2);
        assert(packedSlabs(t, 32768, rows + 10240 + tail, 5120, 20, l2) == (tail < 0 ? 0 : 2));
      }
    }
    for (unsigned g : {1, 3, 10, 19, 20, 21, 32})
      for (unsigned i = 1; i <= 32; ++i)
        for (unsigned k = 1; k <= 32; ++k)
          for (unsigned j : {128, 256, 1280, 2560, 5120, 8192}) checkSlabs(i * N, k * M, 65537, j, g, l2, false);
    assert(planGrad(1024, 512, 129280, 5120, 20, l2, false).extraGroups == 16);
  }
  std::mt19937 rng(101);
  for (unsigned i = 0; i < 50000; ++i) {
    const uint32_t groups = 1 + rng() % 32;
    const uint64_t l2 = 32 * MiB * (rng() % 9);
    const uint32_t t = (1 + rng() % 256) * 128 + (i % 4 == 0);
    const uint32_t h = (1 + rng() % 224) * 256 + (i % 5 == 0);
    const uint32_t v = 1 + rng() % 260000;
    const uint32_t j = std::min<uint32_t>((v + 1) / 2, (1 + rng() % 128) * 128 + (i % 7 == 0));
    checkIntervals((t + M - 1) / M, (v + N - 1) / N, h, groups, l2);
    for (bool extended : {false, true}) checkGrid((t + M - 1) / M, (v + N - 1) / N, h, groups, l2, extended);
    if (M == 256 && h > PACK_ELEMENTS && h % M == 0) {
      const uint32_t panels = (v + N - 1) / N;
      const auto tiles = (t + M - 1) / M;
      const auto grid = projectionGrid(tiles, panels, h - 16, groups, l2, true);
      checkWeightWindow(tiles, panels, h, groups, l2, grid);
    }
    const uint32_t stripe = (1 + rng() % 5) * groups * N;
    const auto band = recomputeBand(t, h, stripe, groups, l2);
    if (band) {
      assert(M == 256 && t >= band * M && stripe % (groups * N) == 0);
      assert(2ULL * band * M * h <= (stripe == N * groups ? l2 / 3 * 2 : l2 / 2) && 2ULL * (t + stripe) * h > l2);
      const uint32_t rows = (t + M - 1) / M;
      std::vector<bool> seen(rows * groups);
      for (uint32_t group = 0; group < groups; ++group) {
        for (uint32_t task = group; task < rows * groups; task += groups) {
          const auto base = task / (band * groups) * band;
          const auto count = std::min(band, rows - base);
          const auto local = task - base * groups;
          const auto index = (base + local % count) * groups + local / count;
          assert(!seen.at(index));
          seen[index] = true;
        }
      }
      assert(std::all_of(seen.begin(), seen.end(), [](bool v) { return v; }));
    }
    checkIntervals((t + M - 1) / M, (j + N - 1) / N, h, groups, l2);
    checkSlabs(t, h, v, j, groups, l2, i % 11 == 0);
    checkStaging(t, h + 16 * (1 + i % 15), v, j);
    checkStaging(t, h + 7, v, j);
  }
  if (M == 256) {
    assert(!projectionPitch(M, 17 * N + 16, 8 * N));
    assert(projectionPitch(M + 1, 17 * N + 16, 8 * N) == 9 * M);
    assert(!projectionPitch(M + 1, 17 * N + 16, 8 * N - 1));
    assert(projectionPitch(M + 1, 17 * N + 7, 8 * N) == 9 * M);
    assert(!projectionPitch(M + 1, 17 * N, 8 * N));
    assert(projectionPitch(M + 1, 7 * M - 16, 8 * N) == 7 * M);
    assert(!projectionPitch(M + 1, 6 * M + 16, 8 * N));
    for (const auto t : {M, M + 1, 2 * M, 4 * M - 1, 4 * M, 5 * M + 1, 8 * M - 1, 8 * M}) {
      checkStaging(t, PACK_ELEMENTS + 16, 11003, 5120);
      checkStaging(t, PACK_ELEMENTS + 48, 24707, 5120);
      checkStaging(t, 27 * M + 16, 128003, 5120);
    }
    assert(projectionPitch(2048, 528, 1024) == 768);
    assert(!projectionPitch(2047, 528, 1024));
    assert(!projectionPitch(2048, 512, 1024));
    assert(projectionPitch(2048, PACK_ELEMENTS + 16, 1024) == PACK_ELEMENTS + M);
    assert(projectionPitch(2048, 3 * PACK_ELEMENTS - 16, 1024) == 3 * PACK_ELEMENTS);
    assert(projectionPitch(2048, 65536 - M - 16, 1024) == 65536 - M);
    assert(!projectionPitch(2048, 65536 - M + 16, 1024));
    assert(!projectionPitch(2048, 65536 - 16, 1024));
    assert(!projectionPitch(2048, PACK_ELEMENTS + N, 1024));
    assert(projectionPitch(2048, PACK_ELEMENTS + 7, 1024) == PACK_ELEMENTS + M);
    for (uint32_t rem = 1; rem < 16; ++rem) {
      checkStaging(769, PACK_ELEMENTS + rem, 17001, 5120);
      checkStaging(3001, 3 * PACK_ELEMENTS - rem, 6311, 3156);
    }
    for (uint32_t n = 1; n <= 3; ++n) {
      checkStaging(4093, n * PACK_ELEMENTS + 16, 65537, 5120);
      checkStaging(4093, n * PACK_ELEMENTS - 16, 65537, 5120);
    }
    assert(!projectionPitch(2048, 527, 1024));
    assert(stagingStripe(3636, 22128, 6610, 3305) == 2304);
    assert(stagingStripe(2814, 20560, 7011, 3506) == 2432);
    assert(stagingStripe(4907, 16400, 12103, 5120, 5120) == 2560);
    assert(stagingStripe(4907, 16400, 12103, 5120, 12160) == 5120);
    assert(stagingStripe(2241, 16432, 10951, 5120, 5120) == 5120);
    assert(stagingStripe(6625, 25008, 1342, 671) == 671);
    assert(stagingStripe(4096, 22128, 65536, 5120) == 3328);
    assert(stagingStripe(414, 35509, 13480, 2560) == 2560);
    assert(stagingStripe(597, 23088, 9461, 4731) == 512);
    assert(stagingStripe(4096, 24576, 65536, 5120) == 5120);
    assert(!stagingStripe(4096, 22128, 65536, 0));
    assert(!usePackedX(2048, 24576, 98304, 20, 192 * MiB));
    assert(usePackedX(2048, 24576, 98304, 20, 192 * MiB, true));
    assert(!usePackedX(2048, 8192, 248320, 20, 192 * MiB, true));
    assert(projectionGrid(8, 768, 24576, 20, 192 * MiB, true).splits == 256);
    assert(projectionGrid(8, 768, 24560, 20, 192 * MiB, true).splits <= 128);
    // The effective half-vocabulary stripe includes a partial final panel.
    for (uint32_t v : {1025, 2049, 4097, 5137, 65537}) {
      for (uint32_t t : {2048, 2049, 8192, 65535}) checkStaging(t, PACK_ELEMENTS + 16, v, std::min(5120u, (v + 1) / 2));
    }
    GradPlan p{};
    p.dzCapacity = 1024;
    planStaging(p, 2048, 16400, 2048, 1024);
    assert(!p.stageSlabs && p.dxWeightRows == 1024);
    planStaging(p, 2048, 16400, 4096, 1024);
    assert(p.stageSlabs == 1 && p.dxWeightRows == 1024);
    p.dzCapacity = 2560;
    planStaging(p, 2048, 16400, 6144, 2560);
    assert(p.dxWeightRows > 1024 && p.dxWeightRows < 2560);
    planStaging(p, 2048, 16384, 6144, 2560);
    assert(!p.dxWeightRows && !p.stageSlabs && !p.pitch);
    assert(recomputeBand(4864, 13824, 5120, 20, 192 * MiB) == 8);
    assert(!recomputeBand(4864, 13824, 5119, 20, 192 * MiB));
    assert(!recomputeBand(4864, 13824, 5120, 0, 192 * MiB));
    assert(!recomputeBand(4864, 2048, 5120, 20, 192 * MiB));
    assert(projectionGrid(32, 512, 9216, 20, 192 * MiB).splits);
    assert(projectionGrid(17, 255, 256, 20, 192 * MiB).splits);
    assert(!projectionGrid(15, 512, 256, 20, 192 * MiB).splits);
    assert(!projectionGrid(8192, 512, 256, 20, 192 * MiB).splits);
    assert(!projectionGrid(19, 600, 13824, 20, 192 * MiB).splits);
    assert(projectionGrid(19, 600, 13824, 20, 192 * MiB, true).splits);
    assert(projectionGrid(26, 1028, 7936, 20, 192 * MiB, true).splits);
    // A broad vocabulary can exceed the old split cap even with
    // enough partials storage. Check panel ownership and load bounds
    // for both a partial wave and a shortened final row band.
    for (uint32_t rows : {17, 18, 21, 22}) {
      for (uint32_t panels : {1864, 1987, 1988}) {
        const auto grid = projectionGrid(rows, panels, 14336, 20, 192 * MiB, true);
        assert(grid.splits > 64 && grid.splits <= 256);
        assert(rows * grid.splits * 3 * M * sizeof(float) <= 192 * MiB / 32);
        checkGrid(rows, panels, 14336, 20, 192 * MiB, true);
        checkGrid(rows, panels, 14336, 20, 192 * MiB, false);
      }
    }
    assert(projectionGrid(19, 600, 25600, 20, 192 * MiB, true).band == 6);
    assert(!projectionGrid(2, 512, 256, 20, 192 * MiB, true).splits);
    // Keep flat dispatch for resident weights or a very short input.
    assert(!projectionGrid(8, 80, 8192, 20, 192 * MiB, true).splits);
    assert(!projectionGrid(3, 80, 32768, 20, 192 * MiB, true).splits);
    assert(!projectionGrid(8, 80, 32768, 20, 192 * MiB).splits);
    assert(!projectionGrid(8, 80, 32768, 20, 0, true).splits);
    assert(projectionGrid(8, 80, 32768, 20, 192 * MiB, true).splits);
    assert(projectionGrid(8, 80, 8192, 20, 128 * MiB, true).splits);
    for (auto groups : {16u, 20u, 24u, 32u})
      for (uint64_t rows = 4; rows < 16; ++rows)
        for (uint64_t panels = groups; panels <= 8 * groups; ++panels)
          checkGrid(rows, panels, 28672, groups, 192 * MiB, true);
    assert(projectionGrid(13, 200, 20480, 20, 192 * MiB, true).splits == 67);
    assert(projectionGrid(15, 280, 24576, 20, 192 * MiB, true).band == 6);
    assert(!recomputeBand(6656, 32768, 0, 20, 192 * MiB));
    assert(recomputeBand(6656, 32768, 2560, 20, 192 * MiB) == 6);
    assert(!projectionGrid(19, 600, 53248, 20, 192 * MiB, true).splits);
    // A five-way split of 820 panels would rotate 32 row tiles by
    // 0.4 of a row per round. Four rounds preserve both axes.
    assert(projectionInterval(32, 512, 9216, 20, 192 * MiB) == 205);
    // 1255 and 32 are coprime. At most 1256 panels on any group.
    assert(projectionInterval(32, 784, 12544, 20, 192 * MiB) == 157);
    const auto large = projectionGrid(26, 280, 32768, 20, 192 * MiB, true);
    assert(large.splits == 94 && large.band == 6);
    assert(!projectionGrid(26, 280, 32768, 20, 192 * MiB, false).splits);
    assert(recomputeBand(6656, 32768, 5120, 20, 192 * MiB) == 4);
    assert(!recomputeBand(6656, 32768, 5120, 20, 0));
    const auto dxOnly = planGrad(8192, 16384, 65536, 5120, 20, 192 * MiB, false);
    assert(dxOnly.dx.wide && !dxOnly.dw.wide && dxOnly.dw.shift == 2);
    // Two rotated windows exactly fill L2 at the boundary. Exercise
    // both cache policies, other L2 sizes and scheduling fallbacks.
    for (bool cached : {false, true}) {
      for (uint32_t mb : {128u, 192u, 256u}) {
        const uint64_t l2 = uint64_t(mb) * MiB;
        const uint32_t rows = l2 / (4 * 8 * (M + 2 * N));
        const auto before = planGrad(rows, 8192, 131072, 5120, 20, l2, cached);
        const auto after = planGrad(rows + N, 8192, 131072, 5120, 20, l2, cached);
        assert(!before.dw.wide && before.dw.shift == 2);
        assert(!after.dw.wide && !after.dw.shift);
        assert(planGrad(rows + 1, 8192, 131072, 5120, 20, l2, cached).dw.shift == 2);
        assert(planGrad(rows + N, 8192, 131072, 5120, 12, l2, cached).dw.shift == 2);
        assert(planGrad(rows + N, 8192, 131072, 1024, 20, l2, cached).dw.shift == 2);
        assert(!planGrad(rows + N, 16384, 131072, 5120, 20, l2, cached).dw.shift);
      }
    }
    assert(planGrad(8192, 12288, 32768, 5120, 20, 192 * MiB, false).dx.wide);
    assert(!planGrad(8192, 14336, 32768, 5120, 20, 128 * MiB, false).dx.wide);
    assert(!planGrad(8192, 16384, 32768, 5120, 20, 0, false).dx.wide);
    assert(!planGrad(8193, 16384, 32768, 5120, 20, 192 * MiB, false).dx.wide);
    const auto dwOnly = planGrad(2048, 20480, 65536, 5120, 20, 192 * MiB, false);
    assert(!dwOnly.dx.wide && dwOnly.dw.wide && !dwOnly.dx.shift && !dwOnly.dw.shift);
    assert(planGrad(512, 256, 1536, 256, 20, 192 * MiB, false).overlapSlabs == 4);
    assert(planGrad(512, 256, 1793, 256, 20, 192 * MiB, false).overlapSlabs == 5);
    assert(planGrad(768, 256, 1023, 256, 20, 192 * MiB, false).overlapSlabs == 0);
    assert(planGrad(8192, 8192, 65536, 5120, 20, 192 * MiB, true).overlapSlabs == 11);
    assert(planGrad(8192, 8192, 65536, 5120, 20, 192 * MiB, false).overlapSlabs == 0);
    for (bool cached : {false, true}) {
      const auto stream = planGrad(16384, 6144, 155137, 5120, 20, 192 * MiB, cached);
      assert(stream.dx.streamNZ && stream.dw.streamNZ && stream.dw.band == 16);
      assert(planGrad(16384, 8192, 155137, 5120, 20, 192 * MiB, cached).dw.band == 8);
      assert(planGrad(32768, 6144, 155137, 5120, 20, 192 * MiB, cached).dw.band == 16);
      assert(planGrad(49152, 6144, 155137, 5120, 20, 192 * MiB, cached).dw.band == 8);
      assert(!planGrad(8192, 6144, 155137, 5120, 20, 192 * MiB, cached).dw.streamNZ);
      assert(!planGrad(16383, 6144, 155137, 5120, 20, 192 * MiB, cached).dw.streamNZ);
      assert(!planGrad(16384, 6144, 155137, 5120, 20, 0, cached).dw.streamNZ);
      assert(!planGrad(65536, 6144, 155137, 5120, 20, 192 * MiB, cached).dw.streamNZ);
      const auto smallW = planGrad(32768, 6144, 155137, 4096, 20, 192 * MiB, cached);
      assert(smallW.dw.streamNZ && !smallW.dx.streamNZ);
    }
    assert(planGrad(8192, 128, 65536, 5120, 20, 192 * MiB, true).overlapSlabs == 0);
  }
  std::printf(
    "M=%u N=%u passed 12870 tile grids, 50000 plans, 100000 grids, 100000 staging checks and 100000 intervals, NZ and "
    "W windows, dZ stride and dW ownership checks\n",
    M, N);
}
