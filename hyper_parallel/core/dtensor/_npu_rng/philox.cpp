// Copyright 2026 Huawei Technologies Co., Ltd
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ============================================================================
#include "_npu_rng/philox.h"

#include <ATen/DeviceGuard.h>
#include <ATen/native/DistributionTemplates.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/NPUGeneratorImpl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <aclnnop/aclnn_set_pytorch_random.h>

namespace hp_rng {
namespace {
Type outputType(at::ScalarType dtype) {
  switch (dtype) {
    case at::kFloat:
      return Type::Float;
    case at::kHalf:
      return Type::Half;
    case at::kBFloat16:
      return Type::BFloat;
    case at::kInt:
      return Type::Int;
    case at::kLong:
      return Type::Long;
    default:
      TORCH_CHECK(false, "Unsupported Philox output dtype ", dtype);
  }
}

void setLayout(Plan &plan, const at::Tensor &output, at::IntArrayRef shape, at::IntArrayRef starts) {
  TORCH_CHECK(shape.size() <= kMaxDims && shape.size() == starts.size() && output.dim() == shape.size(),
              "Invalid Philox slice rank");
  plan.count = output.numel();
  uint64_t stride = 1;
  // Coalesce dense inner dimensions so row sharding needs no index division.
  for (int64_t dim = output.dim() - 1; dim >= 0; --dim) {
    TORCH_CHECK(starts[dim] >= 0 && starts[dim] <= shape[dim] && output.size(dim) <= shape[dim] - starts[dim],
                "Philox slice exceeds global dimension ", dim);
    plan.start += stride * starts[dim];
    if (dim == output.dim() - 1 || stride != plan.stride[plan.lastDim] * plan.extent[plan.lastDim]) {
      if (dim != output.dim() - 1) {
        ++plan.lastDim;
      }
      plan.extent[plan.lastDim] = output.size(dim);
      plan.stride[plan.lastDim] = stride;
    } else {
      plan.extent[plan.lastDim] *= output.size(dim);
    }
    stride *= shape[dim];
  }
}

void setIntegerBounds(Plan &plan, const at::Tensor &output, double first, double second) {
  TORCH_CHECK(first >= INT32_MIN && second <= INT32_MAX && second - first >= 1 && second - first < (1 << 28),
              "Unsupported randint range");
  int64_t low = static_cast<int64_t>(first);
  int64_t high = static_cast<int64_t>(second);
  // Native randint moves bounds inward if casting could round outside [low, high).
  if (output.is_floating_point()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, output.scalar_type(), "philox_bounds", [&] {
      low = at::native::templates::update_from<scalar_t>(low);
      high = at::native::templates::update_to<scalar_t>(high);
    });
  }
  TORCH_CHECK(low < high, "Empty randint range after rounding");
  at::native::templates::check_from_to_in_range(low, high - 1, output.dtype());
  plan.low = low;
  plan.range = high - low;
}

void setTransform(Plan &plan, const at::Tensor &output, Mode mode, double first, double second, int64_t vectorSize) {
  TORCH_CHECK(mode >= Mode::Uniform && mode <= Mode::Dropout && vectorSize > 0 && vectorSize <= 8,
              "Invalid RNG parameters");
  plan.mode = mode;
  plan.vectorSize = vectorSize;
  if (plan.mode == Mode::Integer) {
    setIntegerBounds(plan, output, first, second);
  } else {
    TORCH_CHECK(output.is_floating_point(), "Expected floating point RNG output");
    TORCH_CHECK(plan.mode != Mode::Dropout || output.scalar_type() == at::kFloat, "Expected float dropout scales");
    plan.first = first;
    plan.second = second;
  }
}

void fill(at::Tensor output, at::IntArrayRef shape, at::IntArrayRef starts, at::IntArrayRef blocks,
          at::IntArrayRef offsets, int64_t mode, double first, double second, int64_t vectorSize, int64_t threadIdx,
          int64_t lane, int64_t seed, int64_t offset, int64_t increment, std::optional<at::Generator> generator) {
  const at::DeviceGuard guard(output.device());
  TORCH_CHECK(output.is_contiguous() && output.device().is_privateuseone(), "Expected contiguous NPU storage");
  TORCH_CHECK(aclnnGetPytorchRandom() == 1, "Expected CANN PyTorch RNG mode 1");
  TORCH_CHECK(blocks.size() > 0 && blocks.size() <= kMaxBlocks && blocks.size() == offsets.size(),
              "Invalid native RNG block count");

  TORCH_CHECK(threadIdx >= 0 && threadIdx < kThreads && lane >= 0 && lane < 4 && offset >= 0 && offset % 4 == 0 &&
                increment >= 0 && increment % 4 == 0,
              "Invalid Philox coordinates");
  const Type type = outputType(output.scalar_type());
  Plan plan{};
  setLayout(plan, output, shape, starts);
  setTransform(plan, output, static_cast<Mode>(mode), first, second, vectorSize);
  plan.start += threadIdx + kThreads * lane;
  plan.blocks = blocks.size();
  for (size_t i = 0; i < blocks.size(); ++i) {
    plan.blockStart[i] = blocks[i];
    plan.blockOffset[i] = offsets[i];
  }
  if (increment > 0) {
    auto *gen = at::get_generator_or_default<at_npu::NPUGeneratorImpl>(
      generator, at_npu::detail::getDefaultNPUGenerator(output.device().index()));
    std::lock_guard<std::mutex> lock(gen->mutex_);
    std::tie(seed, offset) = gen->philox_engine_inputs(increment);
  }
  if (plan.count > 0) {
    auto stream = c10_npu::getCurrentNPUStream(output.device().index()).stream();
    launch(stream, output.data_ptr(), type, seed, offset, plan);
    auto status = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    TORCH_CHECK(status == ACL_SUCCESS, "Philox kernel launch failed with ACL status ", status);
  }
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_parallel, m) {
  m.def(
    "_npu_philox_(Tensor(a!) output, int[] shape, int[] starts, int[] blocks, int[] offsets, "
    "int mode, float first, float second, int vector_size, int thread_idx, int lane, int seed, "
    "int offset, int increment, Generator? generator) -> ()");
  m.impl("_npu_philox_", c10::DispatchKey::PrivateUse1, TORCH_FN(fill));
}
}  // namespace hp_rng
