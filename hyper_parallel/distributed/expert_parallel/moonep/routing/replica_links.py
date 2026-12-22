# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Device-only, bandwidth-aware tie breaking for a feasible K64 placement."""
from __future__ import annotations

import torch


class ReplicaLinks:
    """Move entire guest columns, preserving each source's K64 cut and expert order.

    All replicas have the same wire size. Minimize the busiest server's
    directional replica load, then total inter-server traffic. The same edges
    are reversed for dW, so the objective includes both senders and receivers.
    """
    def __init__(self, nodes, device):
        n = len(nodes)
        # Keep an identity candidate first. Bound temporary storage for large
        # groups by trying nearby rotations first, without limiting EP size.
        rows = [list(range(n))]
        budget = max(1, (1 << 17) // n)
        for distance in range(1, n // 2 + 1):
            for i in range(n if 2 * distance != n else n // 2):
                j = (i + distance) % n
                if nodes[i] == nodes[j]:
                    continue
                perm = rows[0].copy()
                perm[i], perm[j] = j, i
                rows.append(perm)
                if len(rows) >= budget:
                    break
            if len(rows) >= budget:
                break
        self.has_candidates = len(rows) > 1
        self.perms = torch.tensor(rows, dtype=torch.long, device=device)
        self.dest = self.perms[0]
        self.nodes = torch.tensor(nodes, dtype=torch.long, device=device)
        self.servers = max(nodes) + 1
        self.order = torch.arange(len(rows), dtype=torch.int32, device=device)

    def select(self, slots, quotas):
        """Return a destination-to-original permutation without a host scalar."""
        n, guests = slots.shape
        width = quotas.shape[1] // n
        home = width - guests
        loads = quotas.view(n, n, width).sum(0, dtype=torch.int32)
        local = loads[:, :home]
        fixed = local.sum(1, dtype=torch.int32)
        largest = local.amax(1)
        incoming = loads[:, home:].sum(1, dtype=torch.int32)
        total = fixed + incoming
        bound = (total + torch.maximum(largest, incoming)).amax()

        # A repaired plan can contain several guest slots. Retain that plan
        # verbatim. Also freeze any expert spanning multiple guest ranks.
        ids = slots[:, 0].long()
        active = ids >= 0
        safe = ids.clamp_min(0)
        counts = torch.zeros(n * home, dtype=torch.int32, device=slots.device)
        counts.scatter_add_(0, safe, active.int())
        frozen = counts.index_select(0, safe) > 1
        owner = safe // home
        source = self.nodes.index_select(0, owner)

        flat = self.perms.flatten()

        def permute(values):
            return values.index_select(0, flat).view_as(self.perms)

        moved = permute(incoming)
        new_load = fixed + moved
        bad = (new_load > total.amax()) | (new_load + torch.maximum(largest, moved) > bound)
        bad |= (self.perms != self.dest) & frozen
        bad |= (permute(owner) == self.dest) & (moved > 0)
        invalid = bad.any(1)
        if guests > 1:
            invalid = invalid | (slots[:, 1:] >= 0).any()

        src = permute(source)
        remote = ((src != self.nodes) & (moved > 0)).int()
        sent = remote.new_zeros((len(self.perms), self.servers))
        recv = torch.zeros_like(sent)
        sent.scatter_add_(1, src, remote)
        recv.scatter_add_(1, self.nodes.expand_as(src), remote)
        peak = torch.maximum(sent.amax(1), recv.amax(1))
        score = peak * (n + 1) + remote.sum(1, dtype=torch.int32)
        # Give every feasible candidate a distinct integer score on all ranks.
        # The identity remains valid even for a wide capacity repair.
        score = score * len(self.perms) + self.order
        score.masked_fill_(invalid & (self.order != 0), 2**31 - 1)
        best = score.argmin().reshape(1)
        return self.perms.index_select(0, best).flatten()
