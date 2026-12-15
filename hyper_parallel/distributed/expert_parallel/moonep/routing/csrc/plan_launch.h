// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

extern "C" int hp_moonep_allocate(void* stream, void* counts, void* ends, void* copies,
    void* status, int32_t ranks, int32_t experts, int32_t capacity, int32_t bytes);

extern "C" int hp_moonep_render(void* stream, void* counts, void* cumulative, void* copies,
    void* output, void* repeats, void* labels, int64_t ranks, int64_t experts, int64_t rank,
    int64_t width, int64_t group, int64_t bytes);

extern "C" int hp_moonep_route_control(void* stream, void* votes, void* table, void* copies,
    void* status, void* repeats, void* packet, int32_t ranks, int32_t experts, int32_t rank,
    int32_t width, int32_t top_k, int32_t routes, int32_t bytes);
