// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Host compiler for the EP8, two home and two guest layout.
#include <algorithm>
#include <cstdint>
#include <numeric>

namespace {
constexpr int R = 8;
constexpr int E = 16;
constexpr int kMaxRows = 1 << 20;

// Match placement.py: first try a minimal migration, then fill receivers.
// Up to 8 * 2^20 rows keeps all integer comparisons exact in the FP32 reference.
int Candidate(const int64_t *counts, int64_t stride, int64_t *out, bool fill, bool reverse = false)
{
    int64_t total = 0;
    int64_t totals[E] = {}, balance[R] = {}, quota[R][R] = {};
    int incoming[R] = {};
    for (int s = 0; s < R; ++s) {
        int64_t rows = 0;
        for (int e = 0; e < E; ++e) {
            const auto n = counts[s * stride + e];
            if (n < 0 || n > kMaxRows) {
                return -1;
            }
            rows += n;
            totals[e] += n;
        }
        if (rows > kMaxRows) {
            return -1;
        }
        total += rows;
    }
    std::fill(out, out + E * R, 0);
    for (int r = 0; r < R; ++r) {
        balance[r] = totals[2 * r] + totals[2 * r + 1] - total / R - (r < total % R);
    }
    for (int i = 0; i < R - 1; ++i) {
        const int s = std::max_element(balance, balance + R) - balance;
        const int t = std::min_element(balance, balance + R) - balance;
        const auto n = fill ? -balance[t] : std::min(balance[s], -balance[t]);
        quota[s][t] += n;
        balance[s] -= n;
        balance[t] += n;
    }
    bool migrated = false;
    for (int r = 0; r < R; ++r) {
        if (balance[r] != 0) {
            return -1;
        }
        const int first = 2 * r + ((totals[2 * r + 1] > totals[2 * r]) != reverse);
        int dest[R];
        std::iota(dest, dest + R, 0);
        std::sort(dest, dest + R, [&](int x, int y) {
            return quota[r][x] == quota[r][y] ? x < y : quota[r][x] > quota[r][y];
        });
        for (int e : {first, first ^ 1}) {
            auto left = totals[e];
            for (int t : dest) {
                const auto n = std::min(left, quota[r][t]);
                if (!n) {
                    continue;
                }
                if (++incoming[t] > 2) {
                    return -1;
                }
                migrated = true;
                out[e * R + t] = n;
                left -= n;
                quota[r][t] -= n;
            }
            out[e * R + r] = left;
        }
        for (auto n : quota[r]) {
            if (n != 0) {
                return -1;
            }
        }
    }
    return migrated;
}
// Evaluate the same physical allocation on all ranks. Each non-home entry
// costs one full W/G replica regardless of its token count.
int64_t Score(const int64_t *counts, int64_t stride, const int64_t *alloc, int &copies)
{
    int64_t traffic[R][R] = {}, loads[R] = {}, remote = 0, peakPair = 0;
    copies = 0;
    for (int e = 0; e < E; ++e) {
        int64_t lo = 0;
        for (int t = 0; t < R; ++t) {
            const auto n = alloc[e * R + t];
            if (!n) continue;
            copies += t != e / 2;
            loads[t] += n;
            int64_t begin = 0;
            for (int s = 0; s < R; ++s) {
                const auto end = begin + counts[s * stride + e];
                if (s != t) {
                    auto rows = std::max<int64_t>(0, std::min(end, lo + n) - std::max(begin, lo));
                    remote += rows;
                    traffic[s][t] += rows;
                    peakPair = std::max(peakPair, traffic[s][t]);
                }
                begin = end;
            }
            lo += n;
        }
    }
    // Experimental row-equivalent costs. Prefer fewer replicas, then avoid
    // concentrating token traffic on a single link or overloading one rank.
    return 1024 * copies + 2 * peakPair + remote / 32 + 2 * *std::max_element(loads, loads + R);
}

void ReturnSmallCopies(int64_t *alloc, int64_t limit)
{
    for (int r = 0; r < R; ++r) {
        int64_t room = limit;
        for (int e = 0; e < E; ++e) room -= alloc[e * R + r];
        for (;;) {
            int best = -1;
            for (int i = 2 * r * R; i < (2 * r + 2) * R; ++i) {
                if (i % R == r || !alloc[i] || alloc[i] > room) continue;
                if (best < 0 || alloc[i] < alloc[best]) best = i;
            }
            if (best < 0) break;
            room -= alloc[best];
            alloc[(best / R) * R + r] += alloc[best];
            alloc[best] = 0;
        }
    }
}

int Select(const int64_t *counts, int64_t stride, int64_t *out, int64_t limit)
{
    int64_t best = INT64_MAX;
    int baselineCopies = -1;
    for (bool reverse : {false, true}) {
        for (bool fill : {false, true}) {
            int64_t candidate[E * R];
            if (Candidate(counts, stride, candidate, fill, reverse) < 0) continue;
            auto consider = [&]() {
                int copies;
                auto score = Score(counts, stride, candidate, copies);
                // The first valid allocation is the legacy choice. Do not buy
                // a smaller token hotspot with additional full expert copies.
                if (baselineCopies < 0) baselineCopies = copies;
                if (copies > baselineCopies) return;
                if (score < best) {
                    best = score;
                    std::copy_n(candidate, E * R, out);
                }
            };
            consider();
            if (limit > 0) {
                ReturnSmallCopies(candidate, limit);
                consider();
            }
        }
    }
    if (best == INT64_MAX) return -1;
    for (int i = 0; i < E * R; ++i) {
        if (out[i] && i / (2 * R) != i % R) return 1;
    }
    return 0;
}
}  // namespace

// Counts may be a strided view of the all-gather packet. The control rows
// contain one position offset, eight target ends and eight physical ids.
extern "C" int compile_ep8_policy(const int64_t *counts, int64_t stride, int rank,
                           int64_t *control, int32_t *table, int64_t *splits, int64_t limit) {
    if (rank < 0 || rank >= 8 || stride < 16) return -1;
    int64_t alloc[16 * 8];
    int status = limit < 0 ? Candidate(counts, stride, alloc, false) : Select(counts, stride, alloc, limit);
    if (limit < 0 && status < 0) {
        status = Candidate(counts, stride, alloc, true);
    }
    if (status < 0) return -1;
    std::fill(table, table + 8 * 32, 0);
    std::fill(splits, splits + 32, 0);
    int guests[8] = {};
    int64_t local = 0;
    for (int e = 0; e < 16; ++e) {
        auto row = control + e * 17;
        int64_t start = 0;
        for (int s = 0; s < rank; ++s) start += counts[s * stride + e];
        row[0] = start - local;
        local += counts[rank * stride + e];
        int64_t lo = 0;
        for (int t = 0; t < 8; ++t) {
            const auto n = alloc[e * 8 + t];
            const auto hi = lo + n;
            bool home = t == e / 2;
            if (!home && n) {
                if (++guests[t] > 2) return -1;
                if (t == rank) ++splits[24 + e / 2];
            }
            int slot = 4 * t + (home ? e % 2 : 1 + guests[t]);
            row[1 + t] = hi;
            row[9 + t] = slot;
            if (n) {
                int64_t begin = 0;
                for (int s = 0; s < 8; ++s) {
                    auto end = begin + counts[s * stride + e];
                    auto overlap = std::max<int64_t>(0, std::min(end, hi) - std::max(begin, lo));
                    table[s * 32 + slot] = static_cast<int32_t>(overlap);
                    if (s == rank) splits[t] += overlap;
                    if (t == rank) splits[8 + s] += overlap;
                    begin = end;
                }
            }
            lo = hi;
        }
    }
    int sent = 0;
    for (int t = 0; t < 8; ++t) {
        if (t == rank) continue;
        for (int i = 0; i < 2; ++i) {
            if (alloc[(2 * rank + i) * 8 + t]) {
                control[16 * 17 + sent++] = i;
                ++splits[16 + t];
            }
        }
    }
    return status;
}

extern "C" int compile_ep8(const int64_t *counts, int64_t stride, int rank,
                           int64_t *control, int32_t *table, int64_t *splits) {
    return compile_ep8_policy(counts, stride, rank, control, table, splits, -1);
}
