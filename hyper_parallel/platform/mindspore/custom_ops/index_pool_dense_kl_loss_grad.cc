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
ms::Tensor npu_index_pool_dense_mla_bsnd(const ms::Tensor &query, const ms::Tensor &key, const ms::Tensor &lse,
                                        double scale) {
    const std::string layout = "BSND";
    const std::optional<ms::Tensor> absent;
    const int64_t max_k = key.shape()[1];
    const int64_t ratio = 1;
    // Full-domain causal LSE is supplied by FA. The caller masks incomplete and future pools.
    const int64_t mask = 0;
    auto output = ms::Tensor(ms::TypeId::kNumberTypeFloat32, std::vector<int64_t>{1, query.shape()[1], 1, max_k});
    ms::TensorToDevice(query, key, lse);
    ms::TensorAllocate({output});
    MS_DISPATCH_ACLNN(aclnnSparseFlashMlaSoftmaxL1Norm, query, key, lse, absent, absent, absent, absent, absent,
                      absent, absent, absent, scale, max_k, ratio, mask, layout, layout, output);
    return output;
}

ms::Tensor npu_index_pool_dense_mla_teacher(const ms::Tensor &query, const ms::Tensor &key, const ms::Tensor &lse,
                                          const ms::Tensor &cu_q, const ms::Tensor &cu_k, double scale) {
    const std::string layout = "TND";
    const std::optional<ms::Tensor> absent;
    const std::optional<ms::Tensor> query_lengths = cu_q;
    const std::optional<ms::Tensor> key_lengths = cu_k;
    const int64_t max_k = key.shape()[0];
    const int64_t ratio = 1;
    const int64_t mask = 3;  // Right-aligned causal suffix, including any incomplete pool.
    auto output = ms::Tensor(ms::TypeId::kNumberTypeFloat32, std::vector<int64_t>{query.shape()[0], 1, max_k});
    ms::TensorToDevice(query, key, lse, cu_q, cu_k);
    ms::TensorAllocate({output});
    MS_DISPATCH_ACLNN(aclnnSparseFlashMlaSoftmaxL1Norm, query, key, lse, absent, query_lengths, key_lengths,
                      absent, absent, absent, absent, absent, scale, max_k, ratio, mask, layout, layout, output);
    return output;
}

std::vector<ms::Tensor> npu_index_pool_kl_from_teacher(
    const ms::Tensor &query, const ms::Tensor &key, const ms::Tensor &weights, const ms::Tensor &target,
    int64_t raw_key_length, int64_t pool_size, int64_t pool_block) {
    constexpr auto fp32 = ms::TypeId::kNumberTypeFloat32;
    auto loss = ms::Tensor(fp32, std::vector<int64_t>{});
    auto dq = ms::Tensor(fp32, query.shape());
    auto dk = ms::Tensor(fp32, key.shape());
    auto dw = ms::Tensor(fp32, weights.shape());
    ms::TensorToDevice(query, key, weights, target);
    ms::TensorAllocate({loss, dq, dk, dw});
    MS_DISPATCH_ACLNN(aclnnIndexPoolDenseKLLossGradFromTeacher, query, key, weights, target,
                     raw_key_length, pool_size, pool_block, loss, dq, dk, dw);
    return {loss, dq, dk, dw};
}

std::vector<ms::Tensor> npu_index_pool_dense_kl_teacher_block(
    const ms::Tensor &query, const ms::Tensor &key, const ms::Tensor &weights,
    const ms::Tensor &teacher_query, const ms::Tensor &teacher_key, const ms::Tensor &maximum,
    const ms::Tensor &denominator, int64_t pool_size, double scale, int64_t pool_block) {
    constexpr auto fp32 = ms::TypeId::kNumberTypeFloat32;
    const auto raw_key_length = teacher_key.shape()[0];
    auto target = ms::Tensor(fp32, std::vector<int64_t>{query.shape()[0], key.shape()[0]});
    ms::TensorToDevice(teacher_query, teacher_key, maximum, denominator);
    ms::TensorAllocate({target});
    MS_DISPATCH_ACLNN(aclnnIndexPoolSoftmaxL1Norm, teacher_query, teacher_key, maximum, denominator,
                     pool_size, scale, pool_block, target);
    return npu_index_pool_kl_from_teacher(query, key, weights, target, raw_key_length, pool_size, pool_block);
}

// cppcheck-suppress syntaxError
MS_CUSTOM_OPS_EXTENSION_MODULE(m) {
    m.def("npu_index_pool_dense_mla_bsnd", PYBOOST_CALLER(1, custom::npu_index_pool_dense_mla_bsnd));
    m.def("npu_index_pool_dense_mla_teacher", PYBOOST_CALLER(1, custom::npu_index_pool_dense_mla_teacher));
    m.def("npu_index_pool_kl_from_teacher", PYBOOST_CALLER(4, custom::npu_index_pool_kl_from_teacher));
    m.def("npu_index_pool_dense_kl_teacher_block", PYBOOST_CALLER(4, custom::npu_index_pool_dense_kl_teacher_block));
}
}  // namespace custom
