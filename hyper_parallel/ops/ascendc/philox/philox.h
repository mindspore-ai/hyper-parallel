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
#pragma once

#include <cstdint>

namespace hp_rng {
constexpr int kMaxDims = 8;
constexpr int kMaxBlocks = 8;
constexpr uint32_t kThreads = 78 * 2048;
enum class Mode { Uniform, Normal, Integer, Dropout };
enum class Type { Float, Half, BFloat, Int, Long };

// Layout strides and blockStart count elements. blockOffset uses NPU generator
// units, so four units advance one Philox counter within a thread.
struct Plan {
  uint64_t count;
  uint64_t start;
  uint64_t extent[kMaxDims];
  uint64_t stride[kMaxDims];
  uint64_t blockStart[kMaxBlocks];
  uint64_t blockOffset[kMaxBlocks];
  uint32_t lastDim;
  uint32_t blocks;
  uint32_t vectorSize;
  Mode mode;
  float first;
  float second;
  int64_t low;
  uint64_t range;
};

void launch(void *stream, void *output, Type type, int64_t seed, int64_t offset, Plan plan);
}  // namespace hp_rng
