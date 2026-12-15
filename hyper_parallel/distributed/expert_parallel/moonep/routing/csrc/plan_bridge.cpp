// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <cstdlib>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "acl/acl_platform.h"
#include "acl/acl_rt.h"
#include "plan_launch.h"
static inline int64_t aligned(int64_t n) { return (n + 7) / 8 * 8; }
static std::vector<torch::Tensor> render(torch::Tensor gathered, torch::Tensor cumulative,
                                torch::Tensor copies, int64_t rank, int64_t width) {
    const int64_t p = gathered.size(0), e = gathered.size(1);
    auto counts = torch::empty({p, p * width}, gathered.options());
    auto repeats = torch::empty({e * p}, gathered.options());
    auto labels = torch::empty({e * p}, gathered.options());
    int64_t group = 1;
    while ((group * p * width) % 32 != 0) ++group;
    const int64_t bytes = (5 * aligned(p * e) + aligned(e) + aligned(p * width)) * 4;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto run = [=]() -> int {
        return hp_moonep_render(stream, gathered.data_ptr(), cumulative.data_ptr(),
            copies.data_ptr(), counts.data_ptr(), repeats.data_ptr(), labels.data_ptr(),
            p, e, rank, width, group, bytes);
    };
    at_npu::native::OpCommand::RunOpApi("MoonEPVirtualCounts", run);
    return {counts, repeats, labels};
}

static int64_t moonep_allocate_bytes(int64_t p, int64_t e) {
    return (2 * aligned(p * e) + 3 * aligned(e) + aligned(p * p) + 2 * aligned(p) + 8) * 4;
}

static int64_t moonep_control_bytes(int64_t p, int64_t e, int64_t width) {
    return (2 * aligned(p * (e + 8)) + aligned(p * p * width) + aligned(e) + 8
            + aligned(8 + 11 * p + e) + aligned(p * e)) * 4;
}

static bool moonep_supported(int64_t p, int64_t e, int64_t capacity, int64_t ub_bytes) {
    if (p <= 0 || p >= 2048 || e <= 0 || e > (1 << 20) || e % p != 0
            || capacity < 0 || capacity > e / p) {
        return false;
    }
    const int64_t width = e / p + capacity;
    const int64_t budget = ub_bytes * 3 / 4;
    const int64_t render_bytes = (5 * aligned(p * e) + aligned(e) + aligned(p * width)) * 4;
    return moonep_allocate_bytes(p, e) <= budget && moonep_control_bytes(p, e, width) <= budget
        && render_bytes <= budget;
}

static void check_table(const torch::Tensor &value, const torch::Tensor &counts,
                        at::ScalarType dtype, std::initializer_list<int64_t> shape) {
    TORCH_CHECK(value.device() == counts.device() && value.scalar_type() == dtype
                && value.is_contiguous() && value.sizes().equals(shape), "invalid MoonEP table");
}

std::vector<torch::Tensor> moonep_allocate(torch::Tensor counts, int64_t capacity, int64_t ub_bytes) {
    TORCH_CHECK(counts.dim() == 2 && counts.scalar_type() == at::kInt && counts.is_contiguous()
                && counts.device().is_privateuseone(), "MoonEP counts must be contiguous NPU int32 [R,E]");
    const int64_t p = counts.size(0), e = counts.size(1);
    TORCH_CHECK(moonep_supported(p, e, capacity, ub_bytes), "unsupported MoonEP UB geometry");
    auto ends = torch::empty({e, p}, counts.options());
    auto copies = torch::empty({p, e / p}, counts.options());
    auto status = torch::empty({7}, counts.options());
    auto stream = c10_npu::getCurrentNPUStream(counts.device().index()).stream(false);
    auto run = [=]() -> int {
        return hp_moonep_allocate(stream, counts.data_ptr(), ends.data_ptr(), copies.data_ptr(),
            status.data_ptr(), p, e, capacity, moonep_allocate_bytes(p, e));
    };
    at_npu::native::OpCommand::RunOpApi("MoonEPAllocate", run);
    return {ends, copies, status};
}

std::vector<torch::Tensor> moonep_render(torch::Tensor votes, torch::Tensor counts, torch::Tensor ends,
    torch::Tensor copies, torch::Tensor status, int64_t rank, int64_t capacity, int64_t top_k,
    int64_t routes, int64_t ub_bytes) {
    TORCH_CHECK(counts.dim() == 2 && counts.scalar_type() == at::kInt && counts.is_contiguous()
                && counts.device().is_privateuseone(), "MoonEP counts must be contiguous NPU int32 [R,E]");
    const int64_t p = counts.size(0), e = counts.size(1);
    TORCH_CHECK(moonep_supported(p, e, capacity, ub_bytes) && rank >= 0 && rank < p
                && top_k > 0 && top_k <= e && routes >= 0 && routes <= INT32_MAX,
                "invalid MoonEP render geometry");
    check_table(votes, counts, at::kLong, {p, e + 8});
    check_table(ends, counts, at::kInt, {e, p});
    check_table(copies, counts, at::kInt, {p, e / p});
    check_table(status, counts, at::kInt, {7});
    const int64_t width = e / p + capacity;
    auto rendered = render(counts, ends, copies, rank, width);
    const auto &table = rendered[0];
    const auto &repeats = rendered[1];
    auto packet = torch::empty({8 + 11 * p + e}, counts.options());
    auto stream = c10_npu::getCurrentNPUStream(counts.device().index()).stream(false);
    auto run = [=]() -> int {
        return hp_moonep_route_control(stream, votes.data_ptr(), table.data_ptr(), copies.data_ptr(),
            status.data_ptr(), repeats.data_ptr(), packet.data_ptr(), p, e, rank, width, top_k, routes,
            moonep_control_bytes(p, e, width));
    };
    at_npu::native::OpCommand::RunOpApi("MoonEPRouteControl", run);
    rendered.push_back(packet);
    return rendered;
}

static int64_t a3_ub_bytes(uint32_t device_index) {
    int64_t arch = 0;
    if (aclrtGetDeviceInfo(device_index, ACL_DEV_ATTR_NPU_ARCH, &arch) != ACL_SUCCESS || arch != 2201) {
        return 0;
    }
    int64_t bytes = 0;
    if (aclrtGetDeviceInfo(device_index, ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE, &bytes) == ACL_SUCCESS && bytes > 0) {
        return bytes;
    }
    // A3 runtimes can report zero for the runtime attribute yet expose UB via the platform API.
    char value[32] = {};
    if (aclplatformGetDeviceInfo(ACL_PLATFORM_AICORE_UB_SIZE, value, sizeof(value)) != ACL_SUCCESS) {
        return 0;
    }
    return std::strtoll(value, nullptr, 10);
}

PYBIND11_MODULE(_moonep_plan, module) {
    module.def("a3_ub_bytes", &a3_ub_bytes);
    module.def("moonep_supported", &moonep_supported);
    module.def("moonep_allocate", &moonep_allocate);
    module.def("moonep_render", &moonep_render);
}
