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

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include "ms_extension/all.h"
#include "module.h"

namespace custom {
namespace {
namespace device = mindspore::device;

template <typename... Args>
void DispatchPoolKeyIndexer(const Args &...args) {
    if (mindspore::common::IsCompileSimulation()) {
        return;
    }
    auto inputs = std::make_tuple(ms::pynative::Arg(args)...);
    auto *device_context = ms::GetCurrentDeviceContext();
    auto stream_id = static_cast<size_t>(mindspore::CurrentStream::id());
    mindspore::kernel::pyboost::PyBoostUtils::DispatchRun(
        std::make_shared<mindspore::runtime::PyBoostDeviceTask>([device_context, stream_id, inputs]() {
            static const std::string aclnn_name = "aclnnPoolKeyIndexerV2";
            device_context->device_res_manager_->UseStreamResInCurrentThread(stream_id);
            auto stream = device_context->device_res_manager_->GetStream(stream_id);
            std::apply([&](auto &...params) {
                // The patched executor exposes different slots for the optional
                // PoolKeyIndexer inputs than PyBoost's generic address updater expects.
                auto [size, executor, acl_params] = GEN_EXECUTOR_CUST(aclnn_name, params...);
                auto params_owner = std::make_shared<decltype(acl_params)>(std::move(acl_params));
                std::function<void()> release = [params_owner]() mutable { params_owner.reset(); };
                std::function<void()> update = nullptr;
                if (size == 0) {
                    DISPATCH_LAUNCH_KERNEL_NO_WS(device_context, aclnn_name, executor, stream, release, update);
                } else {
                    auto workspace = std::make_shared<mindspore::kernel::pyboost::MemBlock>(
                        device_context, size, stream_id);
                    DISPATCH_LAUNCH_KERNEL(device_context, aclnn_name, workspace->ptr_, size, executor, stream,
                                           release, update);
                }
                if (mindspore::runtime::RuntimeConf::GetInstance()->launch_blocking()) {
                    if (!device::ascend::AscendStreamMng::GetInstance().SyncAllStreams()) {
                        MS_LOG(EXCEPTION) << "SyncStream failed for op " << aclnn_name;
                    }
                } else {
                    mindspore::runtime::DeviceAddressUtils::ProcessCrossStreamAddress(
                        aclnn_name, device_context, stream_id, params...);
                }
            }, inputs);
        }));
}
}  // namespace

ms::Tensor npu_pool_key_indexer(const ms::Tensor &query, const ms::Tensor &key, const ms::Tensor &weights,
    int64_t tail_count, int64_t topk, int64_t pool_size) {
    const auto &shape = query.shape();
    auto indices = ms::Tensor(ms::TypeId::kNumberTypeInt32,
        std::vector<int64_t>{shape[0], shape[1], topk + pool_size - 1});
    auto values = ms::Tensor(ms::TypeId::kNumberTypeFloat32, std::vector<int64_t>{0});
    const std::vector<int64_t> tails(shape[0], tail_count);
    const std::optional<std::vector<int64_t>> absent_lengths;
    const std::optional<ms::Tensor> absent;
    const std::string layout = "BSND";
    ms::TensorToDevice(query, key, weights);
    ms::TensorAllocate({indices, values});
    // The adapter consumes complete-block slots and builds each query's causal tail.
    DispatchPoolKeyIndexer(query, key, weights, tails, absent_lengths, absent_lengths, absent, absent, absent,
        topk, pool_size, layout, layout, int64_t{3}, int64_t{-1}, false, int64_t{-1}, int64_t{-1}, int64_t{0},
        indices, values);
    return indices;
}

// cppcheck-suppress syntaxError
MS_CUSTOM_OPS_EXTENSION_MODULE(m) {
    m.def("npu_pool_key_indexer", PYBOOST_CALLER(1, custom::npu_pool_key_indexer));
    m.def("npu_pool_key_indexer_uncached", PYBOOST_CALLER(1, custom::npu_pool_key_indexer));
}
}  // namespace custom
