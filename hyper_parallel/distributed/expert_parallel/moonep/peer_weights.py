# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""EP-scoped FSDP weight publication through CANN virtual memory."""
import ctypes as ct
import logging
import math
import socket

import torch
import torch.distributed as dist


class _PhysicalMemProp(ct.Structure):
    """aclrtPhysicalMemProp, including the nested aclrtMemLocation."""
    _fields_ = [("handle_type", ct.c_int), ("allocation_type", ct.c_int),
                ("mem_attr", ct.c_int), ("device_id", ct.c_uint32),
                ("location_type", ct.c_int), ("reserve", ct.c_uint64)]


def ep_topology(group, device):
    """Use the same SDMA domain criterion as SHMEM's MemSegment::IsSdmaAccessible."""
    pod = ct.c_int64(-1)
    try:
        # ACL_DEV_ATTR_SUPER_POD_ID. Containers on the same host can have different host names.
        if ct.CDLL("libascendcl.so").aclrtGetDeviceInfo(device.index, 405, ct.byref(pod)):
            pod.value = -1
    except (OSError, AttributeError):
        pod.value = -1
    local = (socket.gethostname(), pod.value if 0 <= pod.value < 0xffffffff else None)
    peers = [None] * dist.get_world_size(group)
    dist.all_gather_object(peers, local, group=group)
    return tuple(peers)


def readable(source, destination, fabric):
    """A missing pod ID never grants cross-server access."""
    return source[0] == destination[0] or (fabric and source[1] is not None and source[1] == destination[1])


class PeerWeights:
    """Map two alternating local publications per peer into one indexed NPU table."""

    # Distribute large expert reads across vector cores instead of issuing
    # one very wide GatherV2 row per slot. The byte layout stays unchanged.
    BLOCK_BYTES = 256 * 1024
    lanes = None
    _layout = None

    def __init__(self, group, device, home):
        self.group = group
        self.rank = dist.get_rank(group)
        self.device = device
        self.home = home
        self.base = ct.c_void_p()
        self.handles = {}
        self.mapped = []
        self.bank = 0
        self.table = None

    @classmethod
    def try_open(cls, group, device, width, home, topology):
        """Agree on transport before publishing any weights. Never retry a live transfer."""
        fabric = any(a[0] != b[0] and readable(a, b, True) for a in topology for b in topology)
        owner = cls._open(group, device, width, home, topology, fabric)
        if owner is None and fabric:
            # V2 may be unavailable even with a valid pod ID. Keep local IPC.
            owner = cls._open(group, device, width, home, topology, False)
        return owner

    @classmethod
    def _open(cls, group, device, width, home, topology, fabric):
        owner = cls(group, device, home)
        owner.topology = topology
        count = dist.get_world_size(group)
        peers = [None] * count
        for stage in (lambda: owner._export(width, count, fabric),
                      lambda: owner._authorize(peers, fabric),
                      lambda: owner._map(peers, fabric)):
            try:
                result = stage()
                status = None
            except (OSError, RuntimeError, AttributeError) as exc:
                result, status = None, str(exc)
            votes = [None] * count
            dist.all_gather_object(votes, (status, result), group=group)
            errors = [err for err, _ in votes if err is not None]
            if errors:
                owner._release()
                logging.getLogger(__name__).warning("MoonEP using sparse HCCL for EP group: %s", errors[0])
                return None
            if peers[0] is None:
                peers = [value for _, value in votes]
                if len({value[2:] for value in peers}) != 1:
                    owner._release()
                    raise ValueError("Inconsistent MoonEP weight geometry")
        owner.edges = tuple(value for _, value in votes)  # [reader][publisher]
        owner.mixed = not all(map(all, owner.edges))
        if not any(flag for dst, row in enumerate(owner.edges) for src, flag in enumerate(row) if src != dst):
            owner._release()
            return None
        return owner

    def _export(self, width, count, fabric):
        self.acl = ct.CDLL("libascendcl.so")
        self.signal = torch.zeros(1, dtype=torch.int32, device=self.device)
        prop = _PhysicalMemProp(0, 0, 4, self.device.index, 1, 0)
        alignment = ct.c_size_t()
        self._call("MemGetAllocationGranularity", ct.byref(prop), 0, ct.byref(alignment))
        unit = alignment.value
        self.width = width
        self.pitch = (width + unit - 1) // unit * unit
        self.size = self.pitch * 2 * self.home
        pid, handle = ct.c_int(), ct.c_void_p()
        self._call("DeviceGetBareTgid", ct.byref(pid))
        self._call("ReserveMemAddress", ct.byref(self.base), ct.c_size_t(self.size * count), 0, None, 0)
        self._call("MallocPhysical", ct.byref(handle), ct.c_size_t(self.size), ct.byref(prop), 0)
        self.handles[self.rank] = handle
        if fabric:
            key = (ct.c_uint8 * 128)()  # aclrtMemFabricHandle, ACL_MEM_SHARE_HANDLE_TYPE_FABRIC
            self._call("MemExportToShareableHandleV2", handle, ct.c_uint64(0), 2, ct.byref(key))
            token = bytes(key)
        else:
            key = ct.c_uint64()
            self._call("MemExportToShareableHandle", handle, 0, 0, ct.byref(key))
            token = key.value
        return pid.value, token, width, self.home, self.pitch, fabric

    def _authorize(self, peers, fabric):
        readers = [peer[0] for i, peer in enumerate(peers) if i != self.rank and
                   readable(self.topology[self.rank], self.topology[i], fabric)]
        if not readers:
            return
        pids = (ct.c_int * len(readers))(*readers)
        token = peers[self.rank][1]
        if fabric:
            self._call("MemSetPidToShareableHandleV2", ct.create_string_buffer(token), 2, pids, ct.c_size_t(len(readers)))
        else:
            self._call("MemSetPidToShareableHandle", ct.c_uint64(token), pids, len(readers))

    def _map(self, peers, fabric):
        import torch_npu
        edges = []
        for i, peer in enumerate(peers):
            edges.append(False)
            if not readable(self.topology[i], self.topology[self.rank], fabric):
                continue
            try:
                if i != self.rank:
                    remote = ct.c_void_p()
                    if fabric:
                        self._call("MemImportFromShareableHandleV2", ct.create_string_buffer(peer[1]), 2,
                                   ct.c_uint64(0), ct.byref(remote))
                    else:
                        self._call("MemImportFromShareableHandle", ct.c_uint64(peer[1]), self.device.index,
                                   ct.byref(remote))
                    self.handles[i] = remote
                addr = ct.c_void_p(self.base.value + i * self.size)
                self._call("MapMem", addr, ct.c_size_t(self.size), 0, self.handles[i], 0)
                self.mapped.append(addr)
                edges[i] = True
            except RuntimeError as error:
                if i == self.rank:
                    raise
                logging.getLogger(__name__).warning("MoonEP peer %s -> %s uses HCCL: %s", i, self.rank, error)
        # A mixed table may contain unmapped ranges. Only read_mixed may
        # consume it, using slices from the unanimously agreed edge matrix.
        total = self.size * len(peers)
        storage = torch_npu._C._construct_storage_from_data_pointer(self.base.value, self.device, total)
        self.table = torch.empty(0, dtype=torch.uint8, device=self.device).set_(
            storage, 0, (total // self.pitch, self.pitch))
        return tuple(edges)

    def _call(self, name, *args):
        code = getattr(self.acl, "aclrt" + name)(*args)
        if code:
            raise RuntimeError(f"aclrt{name} failed with status {code}")

    def _fence(self):
        torch.npu.synchronize(self.device)
        dist.barrier(group=self.group)
        torch.npu.synchronize(self.device)

    def _release(self):
        self.table = None
        while self.mapped:
            self._call("UnmapMem", self.mapped.pop())
        for rank in list(self.handles):
            if rank != self.rank:
                self._call("FreePhysical", self.handles.pop(rank))
        if self.rank in self.handles:
            self._call("FreePhysical", self.handles.pop(self.rank))
        if self.base.value:
            self._call("ReleaseMemAddress", self.base)
            self.base = ct.c_void_p()

    def close(self):
        if self.table is not None:
            self._fence()
            self._release()

    def stage(self, homes):
        """Write only the inactive bank. Speculative staging never advances the epoch."""
        offset = self.bank * self.home
        start = self.rank * 2 * self.home + offset
        local = self.table[start:start+self.home]
        widths = [value[0].numel() * value.element_size() for value in homes]
        if sum(widths) != self.width or any(t.shape[0] != self.home for t in homes):
            raise ValueError("Unexpected MXFP8 row width")
        torch.cat([v.view(torch.uint8).reshape(self.home, -1) for v in homes], dim=1,
                  out=local[:, :sum(widths)])
        return offset, widths

    def publish(self, homes, *, staged=None, route_fence=False):
        """Advance once per actual layer. The EP vote can also fence the published bytes."""
        publication = self.stage(homes) if staged is None else staged
        if publication[0] != self.bank * self.home:
            raise RuntimeError("Stale MoonEP weight publication")
        self.bank ^= 1
        # The next publication fence also retires all readers of the previous bank.
        if not route_fence:
            dist.all_reduce(self.signal, group=self.group)
        return publication

    def read_mixed(self, executor, homes, plan, publication):
        """Exchange only unreachable edges and reconstruct the original sorted guest slots."""
        from .expert_parameters import _exchange_mxfp8_rows
        from .routing.bounded import replica_plan

        offset, widths = publication
        missing = tuple((dst, expert) for dst, expert in plan.guest_sources
                        if not self.edges[dst][expert // self.home])
        wire = replica_plan(missing, self.rank, torch.device("cpu"), len(self.edges), self.home)
        start = self.rank * 2 * self.home + offset
        remote = self.table.new_empty((sum(wire.weight_recv), self.width))
        work = None
        if missing:
            send = [self.table[start + slot, :self.width] for slot in wire.send_slots]
            packed = torch.stack(send) if send else remote.new_empty((0, self.width))
            work = _exchange_mxfp8_rows(executor, wire, packed, remote)
        guests = []
        received = iter(remote.unbind())
        for dst, expert in plan.guest_sources:
            if dst == self.rank:
                src, slot = divmod(expert, self.home)
                if self.edges[dst][src]:
                    guests.append(self.table[2 * self.home * src + offset + slot, :self.width])
                else:
                    guests.append(next(received))
        if work is not None:
            work.wait()
        padding = executor.replica_capacity - len(guests)
        guests.extend([self.table[start, :self.width]] * padding)
        # Split views only. Concatenate each field directly into its final
        # buffer, without copying all direct and HCCL rows into a staging table.
        chunks = [row.split(widths) for row in guests]
        result = []
        for index, value in enumerate(homes):
            local = value.view(torch.uint8).reshape(self.home, -1)
            field = torch.cat([local, *(parts[index].unsqueeze(0) for parts in chunks)])
            result.append(field.view(value.dtype).view(self.home + len(guests), *value.shape[1:]))
        return tuple(result)

    def _physical_layout(self, widths, slots):
        """Cache the block permutation for a field-major [home | guest] output."""
        key = (tuple(widths), slots)
        if self._layout is not None and self._layout[0] == key:
            return self._layout[1]
        block = math.gcd(self.BLOCK_BYTES, self.pitch, *widths)
        # Keep the index vector small even for narrow scale fields.
        if block < 4096 or self.width // block * slots > 1 << 20:
            layout = None
        else:
            owners, offsets = [], []
            start = 0
            for width in widths:
                n = width // block
                lane = torch.arange(slots * n, device=self.device)
                owners.append(lane // n)
                offsets.append(lane % n + start)
                start += n
            local = torch.arange(self.home, device=self.device) + 2 * self.rank * self.home
            layout = block, local, torch.cat(owners), torch.cat(offsets)
        self._layout = key, layout
        return layout

    def read(self, homes, guests, publication):
        """Read only after the planner and the publication fence have completed."""
        offset, widths = publication
        # Empty guest slots read a local row, never a remote padding expert.
        ids = torch.where(guests >= 0, guests, self.rank * self.home).long()
        rows = ids + (ids // self.home) * self.home
        slots = self.home + guests.numel()
        layout = self._physical_layout(widths, slots)
        if layout is not None:
            # Gather only payload blocks. The resulting storage is already in
            # MegaMoE field order, so no guest scratch or four full cats.
            block, local, owners, offsets = layout
            bases = (torch.cat((local, rows)) + offset) * (self.pitch // block)
            indices = bases.index_select(0, owners) + offsets
            data = self.table.view(-1, block).index_select(0, indices).view(-1)
            chunks = data.split([slots * width for width in widths])
            return tuple(chunk.view(value.dtype).view(slots, *value.shape[1:])
                         for value, chunk in zip(homes, chunks))
        rows = rows + offset
        if self.pitch > self.BLOCK_BYTES and self.pitch % self.BLOCK_BYTES == 0:
            blocks = self.pitch // self.BLOCK_BYTES
            if self.lanes is None:
                self.lanes = torch.arange(blocks, device=self.device)
            indices = (rows[:, None] * blocks + self.lanes).flatten()
            table = self.table.view(-1, self.BLOCK_BYTES)
            data = table.index_select(0, indices).view(-1, self.pitch)
        else:
            data = self.table.index_select(0, rows)
        data = data[:, :self.width]
        return self._assemble(homes, data, widths)

    def _assemble(self, homes, data, widths):
        physical = []
        for value, chunk in zip(homes, data.split(widths, dim=1)):
            local = value.view(torch.uint8).reshape(self.home, -1)
            both = torch.cat((local, chunk))
            physical.append(both.view(value.dtype).reshape(self.home + data.shape[0], *value.shape[1:]))
        return tuple(physical)
