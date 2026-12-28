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
#include <optional>
#include <string>
#include <vector>

#include "ms_extension/all.h"
#include "module.h"

namespace custom {
ms::Tensor npu_index_pool_sparse_teacher(
    const ms::Tensor &query, const ms::Tensor &key, const ms::Tensor &lse, const ms::Tensor &indices,
    const ms::Tensor &lengths, const std::optional<ms::Tensor> &cu_q, const std::optional<ms::Tensor> &cu_k,
    double scale, int64_t max_k) {
    const std::string layout = cu_q.has_value() ? "TND" : "BSND";
    const std::optional<ms::Tensor> absent;
    const std::optional<ms::Tensor> routes = indices;
    const std::optional<ms::Tensor> counts = lengths;
    const int64_t ratio = 1;
    const int64_t mask = 0;
    auto output = ms::Tensor(ms::TypeId::kNumberTypeFloat32, indices.shape());
    ms::TensorToDevice(query, key, lse, indices, lengths);
    if (cu_q && cu_k) {
        ms::TensorToDevice(cu_q.value(), cu_k.value());
    }
    ms::TensorAllocate({output});
    MS_DISPATCH_ACLNN(aclnnSparseFlashMlaSoftmaxL1Norm, query, key, lse, routes, cu_q, cu_k, absent, absent,
                      absent, counts, absent, scale, max_k, ratio, mask, layout, layout, output);
    return output;
}

// cppcheck-suppress syntaxError
MS_CUSTOM_OPS_EXTENSION_MODULE(m) {
    m.def("npu_index_pool_sparse_teacher", PYBOOST_CALLER(1, custom::npu_index_pool_sparse_teacher));
}
}  // namespace custom
