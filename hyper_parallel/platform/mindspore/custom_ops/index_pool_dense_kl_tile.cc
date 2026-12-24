/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <stdexcept>
#include <vector>

#include "ms_extension/all.h"
#include "module.h"

namespace custom {
std::vector<ms::Tensor> npu_index_pool_dense_kl_tile(
    const ms::Tensor &dots, const ms::Tensor &weights, const ms::Tensor &target,
    const ms::Tensor &row_stats, const ms::Tensor &valid_count) {
    const auto &shape = dots.shape();
    if (shape.size() != 3) {
        throw std::invalid_argument("IndexPoolDenseKLTile dots must have shape [rows, heads, pools].");
    }
    auto loss = ms::Tensor(ms::TypeId::kNumberTypeFloat32, std::vector<int64_t>{shape[0], 8});
    auto d_dot = ms::Tensor(ms::TypeId::kNumberTypeFloat32, shape);
    auto d_weights = ms::Tensor(ms::TypeId::kNumberTypeFloat32, weights.shape());
    ms::TensorToDevice(dots, weights, target, row_stats, valid_count);
    ms::TensorAllocate({loss, d_dot, d_weights});
    MS_DISPATCH_ACLNN(aclnnIndexPoolDenseKLTile, dots, weights, target, row_stats, valid_count,
        loss, d_dot, d_weights);
    return {loss, d_dot, d_weights};
}

MS_CUSTOM_OPS_EXTENSION_MODULE(m) {
    m.def("npu_index_pool_dense_kl_tile", PYBOOST_CALLER(3, custom::npu_index_pool_dense_kl_tile));
}
}  // namespace custom
