#include <ATen/core/grad_mode.h>
#include <ATen/ATen.h>
#include <string_view>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <acl/acl_rt.h>
#include "schedule.h"
#include "recompute_grid.h"

extern "C" void launch_targets(uint32_t, void *, uint8_t *, uint8_t *, uint32_t, uint32_t, int64_t);
extern "C" void launch_grad(void *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                            uint8_t *, uint8_t *, uint8_t *, uint8_t *, cce::GradShape, uint8_t *, uint8_t *, uint8_t *,
                            uint8_t *);
extern "C" void launch_forward(void *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                               uint8_t *, cce::Shape, uint8_t *, uint32_t, uint8_t *, uint8_t *, uint8_t *);

namespace {
using at::Tensor;

uint8_t *ptr(const Tensor &t) { return static_cast<uint8_t *>(t.data_ptr()); }

void check_device() {
  const char *soc = aclrtGetSocName();
  TORCH_CHECK(soc && std::string_view(soc).find("Ascend910B") == 0, "CCE build requires Ascend910B, got ",
              soc ? soc : "<unknown>");
}

void check_launch() {
  const auto status = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
  TORCH_CHECK(status == ACL_SUCCESS, "Ascend C launch failed, ACL status ", status);
}

uint64_t l2Capacity(const Tensor &t) {
  int64_t bytes = 0;
  if (aclrtGetDeviceInfo(t.device().index(), ACL_DEV_ATTR_L2_CACHE_SIZE, &bytes) != ACL_SUCCESS || bytes <= 0) return 0;
  return bytes;
}

int64_t cores(const Tensor &t, aclrtDevAttr attr) {
  int64_t value = 0;
  auto status = aclrtGetDeviceInfo(t.device().index(), attr, &value);
  TORCH_CHECK(status == ACL_SUCCESS && value > 0, "cannot query NPU cores, status ", status);
  return value;
}

void check(const Tensor &t, at::Device device, at::ScalarType dtype) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == dtype && t.is_contiguous(), "expected contiguous ", dtype,
              " on ", device);
  TORCH_CHECK(!t.requires_grad() || !at::GradMode::is_enabled(),
              "Raw CCE operators require no_grad. Use cut_cross_entropy for autograd.");
  if (!t.is_meta()) {
    TORCH_CHECK(t.device().type() == at::kPrivateUse1, "expected an NPU tensor");
    auto format = at_npu::native::get_npu_format(t);
    TORCH_CHECK(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW || format == ACL_FORMAT_NCDHW,
                "internal NPU format unsupported, got ", format);
  }
}

void validate(const Tensor &x, const Tensor &w, const Tensor &y) {
  check(x, x.device(), at::kBFloat16);
  check(w, x.device(), at::kBFloat16);
  check(y, x.device(), at::kLong);
  TORCH_CHECK(x.dim() == 3 && w.dim() == 2 && y.dim() == 2, "expected X[B,S,H], W[V,H], y[B,S]");
  auto b = x.size(0), seq = x.size(1), h = x.size(2), v = w.size(0);
  TORCH_CHECK(b == y.size(0) && seq == y.size(1) && h == w.size(1), "inconsistent CCE dimensions");
  TORCH_CHECK(b > 0 && seq > 0 && h > 0 && v > 0, "dimensions must be positive");
  TORCH_CHECK(y.numel() <= INT32_MAX && v <= INT32_MAX && h <= INT32_MAX, "CCE dimensions exceed int32");
}

int64_t validate_labels(const Tensor &y, int64_t v, int64_t ignore) {
  const auto blocks = std::min<int64_t>((y.numel() + 63) / 64, cores(y, ACL_DEV_ATTR_VECTOR_CORE_NUM));
  auto records = at::empty({blocks, 8}, y.options().dtype(at::kInt));
  auto stream = c10_npu::getCurrentNPUStream().stream(true);
  launch_targets(blocks, stream, ptr(y), ptr(records), y.numel(), v, ignore);
  check_launch();
  const auto host = records.cpu();
  const auto *counts = host.data_ptr<int32_t>();
  int64_t total = 0;
  for (int64_t i = 0; i < blocks; ++i) {
    TORCH_CHECK(counts[i * 8] >= 0, "non-ignored target outside [0, V)");
    total += counts[i * 8];
  }
  return total;
}

using Statistics = std::tuple<Tensor, Tensor, Tensor, Tensor>;
std::tuple<Tensor, Tensor, Tensor> run(const Tensor &x, const Tensor &w, const Tensor &y, int64_t ignore,
                                       bool check_targets, const Tensor &map, int64_t active, Tensor *saved,
                                       int64_t stripe, int64_t budget, bool extended, bool optimize, bool stageWeights,
                                       bool targetOnly = false) {
  auto b = x.size(0), seq = x.size(1), h = x.size(2), v = w.size(0);
  if (map.defined()) {
    b = 1;
    seq = active;
  }
  auto options = x.options().dtype(at::kFloat);
  auto maxima = at::empty({b, seq}, options);
  auto sums = at::empty({b, seq}, options);
  auto rows = at::empty_like(maxima);
  if (x.is_meta()) return {rows, maxima, sums};
  const c10::DeviceGuard guard(x.device());
  check_device();
  if (check_targets) validate_labels(y, v, ignore);
  auto tilesPerBatch = (seq + cce::M - 1) / cce::M;
  const auto available = std::min(cores(x, ACL_DEV_ATTR_CUBE_CORE_NUM), cores(x, ACL_DEV_ATTR_VECTOR_CORE_NUM) / 2);
  TORCH_CHECK(available > 0, "CCE requires a mixed cube/vector core group");
  // A multiple of four row tiles gives 20 groups at most five distinct
  // panel phases for V divisible by 20*N. Nearby phases can reuse W in L2.
  const auto physicalTiles = cce::rowTiles(tilesPerBatch, map.defined(), available);
  const bool balance = physicalTiles != tilesPerBatch;
  tilesPerBatch = physicalTiles;
  const auto tiles = b * tilesPerBatch;
  const auto panels = (v + cce::N - 1) / cce::N;
  const auto total = tiles * panels;
  const auto l2 = l2Capacity(x);
  const uint32_t pitch = optimize ? cce::projectionPitch(b * seq, h, v) : 0;
  // Keep the temporary projection operands below W + 1.5 X. Both are
  // released before returning from forward. No graph retains the copy.
  const bool stageW = stageWeights && !map.defined() && pitch && 2 * (y.numel() + v) * (pitch - h) <= x.numel();
  auto grid = cce::projectionGrid(tiles, panels, h, available, l2, extended);
  if (pitch && !stageW && grid.band > available) {
    uint32_t wave = 8;
    while (wave <= available / 2) wave *= 2;
    grid.band = wave;
  }
  const auto staged = pitch && h > cce::PACK_ELEMENTS && !stageW && !map.defined()
                        ? cce::weightWindow(grid, tiles, panels, pitch, available, l2)
                        : cce::WeightWindow{};
  const int64_t perGroup = cce::projectionInterval(tiles, panels, h, available, l2);
  const auto intervals = grid.splits ? tiles * grid.splits : (total + perGroup - 1) / perGroup;
  const auto groups = std::min<int64_t>(intervals, available);
  // A cache stores output tiles in forward order. This also covers partial
  // per-sample rows and the uneven row tiles produced by compaction.
  int64_t cachedCols = 0;
  if (saved && stripe % cce::N == 0) {
    // Charge physical rows, including each sample's padding. Retain a
    // prefix of complete slabs so the next projection starts at a panel.
    const int64_t capacity = budget / (2 * tiles * cce::M);
    cachedCols = budget ? std::min(v / 2, capacity) / stripe * stripe : panels * cce::N;
    if (cachedCols) *saved = at::empty({tiles, cachedCols / cce::N, cce::M, cce::N}, x.options());
  }
  const bool pack = optimize && !map.defined() && (grid.splits || (seq % 64 == 0 && v % cce::N == 0)) &&
                    cce::usePackedX(seq, h, v, available, l2, cce::packWindow(tiles, grid.splits) != 0);
  const uint32_t window = pack ? cce::packWindow(tiles, grid.splits) : 0;
  cce::Shape shape{uint32_t(seq),
                   uint32_t(h),
                   uint32_t(v),
                   uint32_t(tilesPerBatch),
                   uint32_t(panels),
                   uint32_t(groups),
                   uint64_t(total),
                   uint64_t(perGroup),
                   ignore,
                   balance ? uint32_t((seq + 15) / 16) : 0,
                   uint32_t(cachedCols),
                   grid.splits,
                   grid.band,
                   pitch,
                   (stageW || staged.count) ? pitch : 0,
                   uint32_t(pack),
                   0,
                   staged.count,
                   0,
                   0,
                   window,
                   uint32_t(targetOnly)};
  // With every column saved, both Cube and Vector address the cache
  // directly. Only an uncached panel needs a separate ring slot.
  const auto workspace = cachedCols >= v ? *saved : at::empty({groups, cce::SLOTS, cce::M, cce::N}, x.options());
  // A rectangular range owns one row tile. A flat interval may
  // straddle two row tiles and needs two independently addressed slots.
  Tensor partials;
  if (grid.splits)
    partials = at::empty({intervals, 3, cce::M}, options);
  else if (perGroup % panels)
    partials = at::empty({intervals, 2, 3, cce::M}, options);
  auto stream = c10_npu::getCurrentNPUStream().stream(true);
  auto packedX = x;
  if (map.defined())
    packedX = at::empty({seq, pitch ? pitch : h}, x.options());
  else if (pack)
    packedX = at::empty({(window ? window : tiles) * cce::M, h}, x.options());
  else if (pitch)
    packedX = at::empty({y.numel() + (stageW ? v : staged.rows), pitch}, x.options());
  auto packedY = map.defined() ? at::empty({seq}, y.options()) : y;
  launch_forward(stream, ptr(packedX), ptr(w), ptr(packedY), ptr(workspace), ptr(rows), ptr(maxima), ptr(sums),
                 partials.defined() ? ptr(partials) : nullptr, shape, map.defined() ? ptr(map) : nullptr, y.numel(),
                 ptr(x), ptr(y), cachedCols ? ptr(*saved) : nullptr);
  check_launch();
  return {rows, maxima, sums};
}

// Skip ignored rows in both the online statistics and all four GEMMs.
Statistics train(const Tensor &x, const Tensor &w, const Tensor &y, int64_t ignore, bool checkTargets, bool compact,
                 int64_t stripe, int64_t budget, Tensor &cache, bool store = false, bool extended = false,
                 bool optimize = false, bool stageWeights = false) {
  validate(x, w, y);
  const auto tokens = y.numel();
  auto empty = at::empty({0}, y.options().dtype(at::kInt));
  Tensor *saved = store || budget ? &cache : nullptr;
  auto dense = [&](bool check) -> Statistics {
    auto [rows, m, s] = run(x, w, y, ignore, check, {}, 0, saved, stripe, budget, extended, optimize, stageWeights);
    return {rows.sum(), m, s, empty};
  };
  if (!compact || !checkTargets || x.is_meta() || tokens < 2 * cce::M || x.size(2) >= 65536) return dense(checkTargets);
  const c10::DeviceGuard guard(x.device());
  check_device();
  const int64_t active = validate_labels(y, w.size(0), ignore);
  if (!active) {
    auto options = x.options().dtype(at::kFloat);
    return {at::zeros({}, options), at::empty({1, 0}, options), at::empty({1, 0}, options),
            at::zeros({tokens}, empty.options())};
  }
  if (tokens - active < cce::M) return dense(false);
  if (x.size(2) > cce::SCALE_TILE || x.size(2) % 16) {
    const auto groups = std::min(cores(x, ACL_DEV_ATTR_CUBE_CORE_NUM), cores(x, ACL_DEV_ATTR_VECTOR_CORE_NUM) / 2);
    if (!cce::compactSavesWork(x.size(0), x.size(1), x.size(2), w.size(0), active, groups)) return dense(false);
  }
  auto valid = y.ne(ignore).flatten();
  auto map = valid.to(at::kInt).cumsum(0, at::kInt).masked_fill_(valid.logical_not(), 0);
  auto [rows, m, s] = run(x, w, y, ignore, false, map, active, saved, stripe, budget, extended, optimize, stageWeights);
  return {rows.sum(), m, s, map};
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> bounded_forward(const Tensor &x, const Tensor &w, const Tensor &y,
                                                                   int64_t ignore, int64_t stripe, int64_t budget,
                                                                   bool checkTargets, bool compact, bool store,
                                                                   bool extended, bool optimize, bool stageWeights) {
  TORCH_CHECK(stripe > 0 && stripe <= 32768, "stripe_size must be in [1, 32768]");
  TORCH_CHECK(budget >= 0, "cache budget must be nonnegative");
  TORCH_CHECK(!store || !budget, "store_logits and cache_bytes are mutually exclusive");
  TORCH_CHECK(!store || stripe % cce::N == 0, "store_logits requires a panel-aligned stripe_size");
  Tensor cache = at::empty({0}, x.options());
  auto [loss, m, s, map] =
    train(x, w, y, ignore, checkTargets, compact, stripe, budget, cache, store, extended, optimize, stageWeights);
  return {loss, m, s, map, cache};
}

// Labels are validated and compacted globally before being translated to
// shard-relative indices. A non-owner uses local V as a non-ignored sentinel.
Statistics vocab_forward(const Tensor &x, const Tensor &w, const Tensor &y, int64_t stripe, int64_t budget,
                         bool store) {
  validate(x, w, y);
  TORCH_CHECK(stripe > 0 && stripe <= 32768 && stripe % cce::N == 0, "invalid TP stripe");
  TORCH_CHECK(budget >= 0 && !(store && budget), "invalid TP projection budget");
  auto cache = at::empty({0}, x.options());
  auto [target, m, s] =
    run(x, w, y, -1, false, {}, 0, store || budget ? &cache : nullptr, stripe, budget, true, true, false, true);
  return {target, m, s, cache};
}

std::tuple<Tensor, Tensor> backward(const Tensor &x, const Tensor &w, const Tensor &y, const Tensor &m, const Tensor &s,
                                    const std::optional<Tensor> &upstream, int64_t ignore, int64_t stripe,
                                    bool check_targets, const std::optional<Tensor> &map,
                                    const std::optional<Tensor> &cache, bool recomputeGrid, bool optimize,
                                    bool keepAccumulator) {
  validate(x, w, y);
  check(m, x.device(), at::kFloat);
  check(s, x.device(), at::kFloat);
  if (map) {
    check(*map, x.device(), at::kInt);
    TORCH_CHECK(map->dim() == 1 && map->numel() == y.numel() && x.size(2) < 65536 && m.dim() == 2 && m.size(0) == 1 &&
                  m.numel() < y.numel() && m.sizes() == s.sizes(),
                "inconsistent packed row map or statistics");
  } else {
    TORCH_CHECK(m.sizes() == y.sizes() && s.sizes() == y.sizes(), "expected m and s shaped like y");
  }
  if (upstream) {
    check(*upstream, x.device(), at::kFloat);
    TORCH_CHECK(upstream->dim() == 0, "upstream must be a scalar");
  }
  TORCH_CHECK(stripe > 0 && stripe <= 32768, "stripe_size must be in [1, 32768]");
  const int64_t tokens = m.numel(), h = x.size(2), v = w.size(0);
  // Keep even small vocabularies tiled. Only V=1 needs a single column.
  const auto requestedStripe = stripe;
  stripe = std::min(stripe, (v + 1) / 2);
  int64_t cachedCols = 0, cacheRows = 0;
  const int64_t seq = map ? tokens : x.size(1);
  if (cache) {
    check(*cache, x.device(), at::kBFloat16);
    TORCH_CHECK(tokens && cache->dim() == 4 && cache->size(2) == cce::M && cache->size(3) == cce::N,
                "invalid projection cache layout");
    cachedCols = cache->size(1) * cce::N;
    cacheRows = cache->size(0);
    const auto tiles = (seq + cce::M - 1) / cce::M;
    const auto groups = !map || x.is_meta()
                          ? 0
                          : std::min(cores(x, ACL_DEV_ATTR_CUBE_CORE_NUM), cores(x, ACL_DEV_ATTR_VECTOR_CORE_NUM) / 2);
    const auto expected = cce::rowTiles(tiles, map.has_value(), groups) * (tokens / seq);
    TORCH_CHECK(cacheRows == expected, "invalid projection cache row count");
    if (cachedCols >= v) {
      TORCH_CHECK(cachedCols - v < cce::N && requestedStripe % cce::N == 0, "invalid full projection cache");
      // A non-aligned final slab is allowed, but its starting column
      // must coincide with a saved panel.
      stripe = std::min(v, requestedStripe);
    } else {
      TORCH_CHECK(stripe % cce::N == 0 && cachedCols > 0 && cachedCols <= v / 2 && cachedCols % stripe == 0,
                  "invalid bounded projection cache");
    }
  }
  auto dx = at::empty_like(x);
  auto dw = at::empty_like(w);
  TORCH_CHECK(!keepAccumulator || !map, "FP32 dX requires dense or precompacted rows");
  if (x.is_meta()) return {keepAccumulator ? dx.to(at::kFloat) : dx, dw};
  const c10::DeviceGuard guard(x.device());
  check_device();
  if (check_targets) validate_labels(y, v, ignore);
  if (!tokens) return {keepAccumulator ? dx.to(at::kFloat).zero_() : dx.zero_(), dw.zero_()};
  const auto groups = std::min(cores(x, ACL_DEV_ATTR_CUBE_CORE_NUM), cores(x, ACL_DEV_ATTR_VECTOR_CORE_NUM) / 2);
  TORCH_CHECK(groups > 0, "CCE requires a mixed cube/vector core group");
  const auto l2 = l2Capacity(x);
  if (optimize && !map) stripe = cce::stagingStripe(tokens, h, v, stripe, cachedCols);
  auto plan = cce::planGrad(tokens, h, v, stripe, groups, l2, cachedCols != 0, optimize);
  if (map) {
    plan.extraGroups = plan.prefixTiles = plan.nzGrad = 0;
    plan.dzCapacity = stripe;
  }
  if (recomputeGrid) plan.recomputeBand = cce::recomputeBand(tokens, h, stripe, groups, l2);
  if (optimize && cce::M == 256) {
    if (map) {
      // Packed X owns the dX prefix. Use only the unclaimed dW suffix
      // for staging, never the dX space containing X or dZ.
      cce::planStaging(plan, tokens, h, v, stripe, true);
      if (plan.stageSlabs || plan.borrowSlab) plan.overlapSlabs = 0;
    } else if (cachedCols) {
      cce::planCachedStaging(plan, tokens, h, v, stripe);
    } else if (!plan.overlapSlabs) {
      plan.nzSlabs = cce::packedSlabs(tokens, h, v, stripe, groups, l2);
      cce::planStaging(plan, tokens, h, v, stripe);
    }
  }
  cce::GradShape shape{uint32_t(tokens),    uint32_t(h),          uint32_t(v),
                       uint32_t(stripe),    uint32_t(groups),     ignore,
                       uint32_t(y.numel()), uint32_t(cachedCols), plan,
                       uint32_t(seq),       uint32_t(cacheRows),  uint32_t(keepAccumulator)};
  // A full cache selects readSaved for every slab. No projection is
  // launched and the slot argument stays unused. The cache is read-only.
  const auto slots = cachedCols >= v ? *cache : at::empty({groups, cce::SLOTS, cce::M, cce::N}, x.options());
  // The BF16 dX output is not live until Finalize. Reuse its storage as
  // packed [T, J] scratch, keeping the FP32 running sum separate.
  const int64_t used = map ? tokens * h : 0;
  const int64_t dzSize = tokens * plan.dzCapacity;
  auto dz = dx.numel() - used >= dzSize ? dx.view(-1).narrow(0, used, dzSize)
                                        : at::empty({tokens, plan.dzCapacity}, x.options());
  auto packedY = map ? at::empty({tokens}, y.options()) : y;
  auto acc = at::empty({tokens, plan.accPitch ? plan.accPitch : h}, x.options().dtype(at::kFloat));
  auto stream = c10_npu::getCurrentNPUStream().stream(true);
  launch_grad(stream, map ? ptr(dx) : ptr(x), ptr(w), ptr(packedY), ptr(m), ptr(s), upstream ? ptr(*upstream) : nullptr,
              ptr(slots), ptr(dz), ptr(acc), ptr(dx), ptr(dw), shape, map ? ptr(*map) : nullptr, ptr(x), ptr(y),
              cache ? ptr(*cache) : nullptr);
  check_launch();
  if (keepAccumulator) return {acc.narrow(1, 0, h).view(x.sizes()).contiguous(), dw};
  return {dx, dw};
}

}  // namespace

TORCH_LIBRARY(ascendc_cce, m) {
  m.def(
    "_bounded_forward(Tensor x, Tensor w, Tensor y, int ignore_index, int stripe_size, int cache_bytes, "
    "bool check_targets, bool compact, bool store_logits=False, bool extended_grid=False, bool optimize_gemm=False, "
    "bool stage_weights=False) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def(
    "_vocab_forward(Tensor x, Tensor w, Tensor y, int stripe_size, int cache_bytes, bool store_logits) -> "
    "(Tensor, Tensor, Tensor, Tensor)");
  m.def(
    "cce_grad(Tensor x, Tensor w, Tensor y, Tensor m, Tensor s, Tensor? upstream=None, "
    "int ignore_index=-100, int stripe_size=5120, bool check_targets=True, "
    "Tensor? row_map=None, Tensor? projection_cache=None, bool recompute_grid=False, bool optimize_gemm=False, "
    "bool keep_accumulator=False) -> "
    "(Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(ascendc_cce, PrivateUse1, m) {
  m.impl("_bounded_forward", &bounded_forward);
  m.impl("_vocab_forward", &vocab_forward);
  m.impl("cce_grad", &backward);
}

TORCH_LIBRARY_IMPL(ascendc_cce, Meta, m) {
  m.impl("_bounded_forward", &bounded_forward);
  m.impl("_vocab_forward", &vocab_forward);
  m.impl("cce_grad", &backward);
}
