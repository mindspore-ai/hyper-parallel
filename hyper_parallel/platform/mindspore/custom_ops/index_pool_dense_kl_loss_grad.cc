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

#include <vector>

#include "ms_extension/all.h"
#include "module.h"

namespace custom {
std::vector<ms::Tensor> npu_index_pool_dense_kl_loss_grad(
    const ms::Tensor &query, const ms::Tensor &key, const ms::Tensor &weights,
    const ms::Tensor &teacher_query, const ms::Tensor &teacher_key, const ms::Tensor &maximum,
    const ms::Tensor &denominator, const std::vector<int64_t> &documents, int64_t pool_size,
    double scale, int64_t query_block, int64_t pool_block) {
    constexpr auto fp32 = ms::TypeId::kNumberTypeFloat32;
    auto loss = ms::Tensor(fp32, std::vector<int64_t>{});
    auto dq = ms::Tensor(fp32, query.shape());
    auto dk = ms::Tensor(fp32, key.shape());
    auto dw = ms::Tensor(fp32, weights.shape());
    ms::TensorToDevice(query, key, weights, teacher_query, teacher_key, maximum, denominator);
    ms::TensorAllocate({loss, dq, dk, dw});
    MS_DISPATCH_ACLNN(aclnnIndexPoolDenseKLLossGrad, query, key, weights, teacher_query, teacher_key,
                     maximum, denominator, documents, pool_size, scale, query_block, pool_block,
                     loss, dq, dk, dw);
    return {loss, dq, dk, dw};
}

std::vector<ms::Tensor> npu_index_pool_dense_kl_teacher_block(
    const ms::Tensor &query, const ms::Tensor &key, const ms::Tensor &weights,
    const ms::Tensor &teacher_query, const ms::Tensor &teacher_key, const ms::Tensor &maximum,
    const ms::Tensor &denominator, int64_t pool_size, double scale, int64_t pool_block) {
    constexpr auto fp32 = ms::TypeId::kNumberTypeFloat32;
    const auto raw_key_length = teacher_key.shape()[0];
    auto target = ms::Tensor(fp32, std::vector<int64_t>{query.shape()[0], key.shape()[0]});
    auto loss = ms::Tensor(fp32, std::vector<int64_t>{});
    auto dq = ms::Tensor(fp32, query.shape());
    auto dk = ms::Tensor(fp32, key.shape());
    auto dw = ms::Tensor(fp32, weights.shape());
    ms::TensorToDevice(query, key, weights, teacher_query, teacher_key, maximum, denominator);
    ms::TensorAllocate({target, loss, dq, dk, dw});
    MS_DISPATCH_ACLNN(aclnnIndexPoolSoftmaxL1Norm, teacher_query, teacher_key, maximum, denominator,
                     pool_size, scale, pool_block, target);
    MS_DISPATCH_ACLNN(aclnnIndexPoolDenseKLLossGradFromTeacher, query, key, weights, target,
                     raw_key_length, pool_size, pool_block, loss, dq, dk, dw);
    return {loss, dq, dk, dw};
}

MS_CUSTOM_OPS_EXTENSION_MODULE(m) {
    m.def("npu_index_pool_dense_kl_loss_grad_aclnn", PYBOOST_CALLER(4, custom::npu_index_pool_dense_kl_loss_grad));
    m.def("npu_index_pool_dense_kl_teacher_block", PYBOOST_CALLER(4, custom::npu_index_pool_dense_kl_teacher_block));
}
}  // namespace custom
