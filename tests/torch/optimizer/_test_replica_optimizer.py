# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Mixed AdamW/Muon checkpoint, update parity and shard overlap on real process groups."""

import os
import tempfile
from functools import partial
from typing import Optional
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel import Replicate, Shard, SkipDTensorDispatch, distribute_tensor, init_device_mesh
from hyper_parallel.core import distributed_checkpoint as dcp
from hyper_parallel.core.fully_shard.api import fully_shard
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from hyper_parallel.core.optimizer import (
    AdamW, Muon, OptimizerLeaf, ReplicaDedupConfig, ShardedOptimizer, ShardingPolicy, StateSpec,
    build_sharded_optimizer, get_hyper_optimizer,
)
from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from tests.torch.utils import init_dist_gloo


def _local_params(opt) -> list[nn.Parameter]:
    """Return the parameters actually passed to the local optimizer."""
    return [param for group in opt.param_groups for param in group["params"]]


def _local_model(size: Optional[int], bucket_bytes: int = 20, legacy_size: Optional[int] = None):
    """Build a mixed Muon and AdamW model with explicit replica groups and small buckets."""
    torch.manual_seed(11)
    model = nn.Sequential(nn.Linear(7, 5), nn.Linear(5, 7), nn.Linear(7, 3)).bfloat16()
    groups = {name: dist.group.WORLD for name, _ in model.named_parameters()}
    leaves = {
        "muon": OptimizerLeaf(partial(Muon, hsdp_replica_count=legacy_size),
                              [{"params": [model[0].weight, model[1].weight], "lr": 0.01}]),
        "adamw": OptimizerLeaf(AdamW, [{
            "params": [model[2].weight, model[2].bias, model[0].bias, model[1].bias], "lr": 0.01, "amsgrad": True,
        }]),
    }
    dedup = {"dedup_size": {"dense": size}} if size is not None else {}
    with patch.object(ReplicaDedupConfig, "bucket_size_bytes", return_value=bucket_bytes):
        opt = build_sharded_optimizer(model, leaves, fp32_main_params=True, replica_dedup=dedup, replica_groups=groups)
    return model, opt


def _step(model: nn.Module, opt, index: int) -> None:
    """Apply deterministic gradients, leaving the first bias unused for ten steps."""
    torch.manual_seed(31 + index)
    for name, param in model.named_parameters():
        if name != "0.bias" or index >= 10:
            param.grad = torch.randn_like(param)
    opt.step()
    opt.zero_grad()


def _assert_same(model: nn.Module, reference: nn.Module) -> None:
    """Compare local parameter values with zero numerical tolerance."""
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(to_local_if_dtensor(actual), to_local_if_dtensor(expected), rtol=0, atol=0)


def _check_state_copies(state: dict, expected: int) -> None:
    """Check the effective layout for local moments and FP32 masters before DCP planning."""
    moments = [v for k, v in state.items() if k.startswith("state.") and torch.is_tensor(v)]
    masters = state["_mixed_precision_optimizer"]["fp32_from_fp16_params"]
    assert moments and masters
    for tensor in (*moments, *masters.values()):
        info = tensor.chunk_info
        assert info.replica_count == expected, f"Expected {expected} HSDP copies, got {info}"


def _restart(path: str, asynchronous: bool) -> None:
    """Compare distributed checkpoint recovery against uninterrupted local updates."""
    model, opt = _local_model(2, legacy_size=4) if asynchronous else _local_model(None, legacy_size=2)
    assert len(opt.replica_sync.batches["adamw"]) == 4
    ref, base = _local_model(1)
    for index in range(10):
        _step(model, opt, index)
        _step(ref, base, index)
        _assert_same(model, ref)
    payload = {"optimizer": opt.state_dict(), "model": model.state_dict()}
    _check_state_copies(payload["optimizer"], 2)
    kwargs = {"checkpoint_id": path, "enable_consistency_check": True}
    expected = {k: v.detach().clone() for k, v in opt.state_dict().items() if isinstance(v, torch.Tensor)}
    masters = {p.model_name: p.detach().clone() for p in _local_params(opt)}
    if asynchronous:
        task = dcp.async_save(payload, **kwargs)
        _step(model, opt, 10)
        metadata = task.persist_completion.result(timeout=120)
    else:
        metadata = dcp.save(payload, **kwargs)
    # Both two-rank subgroups report the same three rectangles. Only one copy is written.
    for key in ("state.2.weight.exp_avg", "_mixed_precision_optimizer.fp32_from_fp16_params.2.weight"):
        chunks = metadata.state_dict_metadata["optimizer." + key].chunks
        actual = sorted((chunk.offsets, chunk.sizes) for chunk in chunks)
        wanted = [((0, 0), (2, 7)), ((2, 0), (1, 4)), ((2, 4), (1, 3))]
        assert actual == wanted, f"Invalid DCP rectangles, expected={wanted}, actual={actual}"
    # Changing the transfer boundaries must preserve FP32 ownership and the DCP rectangles.
    model, opt = _local_model(2, bucket_bytes=128 if asynchronous else 20)
    assert len(opt.replica_sync.batches["adamw"]) == (1 if asynchronous else 4)
    target = {"optimizer": opt.load_template(), "model": model.state_dict()}
    dcp.load(target, checkpoint_id=path)
    opt.load_state_dict(target["optimizer"])
    restored = opt.state_dict()
    for key, value in expected.items():
        torch.testing.assert_close(restored[key], value, rtol=0, atol=0)
    for param in _local_params(opt):
        torch.testing.assert_close(param, masters[param.model_name], rtol=0, atol=0)
    # Rebuild the local intersections with four owners, overriding the legacy two-rank limit.
    resized, resized_opt = _local_model(4, legacy_size=2)
    target = {"optimizer": resized_opt.load_template(), "model": resized.state_dict()}
    _check_state_copies(target["optimizer"], 1)
    dcp.load(target, checkpoint_id=path)
    resized_opt.load_state_dict(target["optimizer"])
    _assert_same(resized, ref)
    for index in range(10, 20):
        _step(model, opt, index)
        _step(resized, resized_opt, index)
        _step(ref, base, index)
        _assert_same(model, ref)
        _assert_same(resized, ref)


def _mesh_updates(device: str, directory: str = "") -> None:
    """Compare mixed optimizer updates and optional checkpoint recovery on a two-axis mesh."""
    mesh = init_device_mesh(device, (2, 2), mesh_dim_names=("replicate", "shard"))
    data = torch.arange(32, device=device, dtype=torch.float32).view(8, 4) * 0.01

    def build(shard_overlap: bool):
        model = nn.ParameterList([
            nn.Parameter(distribute_tensor((data + i).bfloat16(), mesh, (Replicate(), Shard(i % 2))))
            for i in range(10)
        ])
        leaves = {
            "muon": OptimizerLeaf(lambda groups: Muon(groups, overlap_shard_comm=shard_overlap),
                                  [{"params": list(model)[:8], "lr": 0.01}]),
            "adamw": OptimizerLeaf(AdamW, [{"params": list(model)[8:], "lr": 0.01}]),
        }
        dedup = {"dedup_size": {"dense": -1 if shard_overlap else 1}}
        with patch.object(ReplicaDedupConfig, "bucket_size_bytes", return_value=128):
            opt = build_sharded_optimizer(model, leaves, fp32_main_params=True, replica_dedup=dedup)
        return model, opt

    def update(model, opt, seed):
        torch.manual_seed(seed)
        for param in model:
            grad = torch.randn(8, 4, device=device).bfloat16()
            param.grad = distribute_tensor(grad, mesh, param.placements)
        with SkipDTensorDispatch(no_skip={torch.zeros_like}):
            opt.step()
        opt.zero_grad()

    candidate, reference = build(True), build(False)
    for index in range(5):
        update(*candidate, index)
        update(*reference, index)
        _assert_same(candidate[0], reference[0])
        if directory and index == 1:
            dcp.save({"optimizer": candidate[1].state_dict()}, checkpoint_id=directory, enable_consistency_check=True)
            candidate = build(True)
            restored = {"optimizer": candidate[1].load_template()}
            dcp.load(restored, checkpoint_id=directory)
            candidate[1].load_state_dict(restored["optimizer"])
            _assert_same(candidate[0], reference[0])


def _mixed_replica_axes() -> None:
    """Resolve all three domains independently, even when two meshes use the same ranks."""
    dense = init_device_mesh("cpu", (4, 1), mesh_dim_names=("fsdp_replicate", "fsdp_shard"))
    expert = init_device_mesh("cpu", (2, 2), mesh_dim_names=("edp_replicate", "edp_shard"))
    vocab = init_device_mesh("cpu", (4, 1), mesh_dim_names=("vdp_replicate", "vdp_shard"))
    data = torch.arange(35, dtype=torch.float32).view(7, 5)
    results = []
    for settings, expected in (
            ({}, [4, 2, 4]),
            ({"dense": 2}, [2, 2, 4]),
            ({"expert": 1, "vocab": 2}, [4, 1, 2]),
            ({"dense": 1, "expert": 1, "vocab": 1}, [1, 1, 1])):
        model = nn.ParameterList([
            nn.Parameter(distribute_tensor(data + i, mesh, (Replicate(), Shard(0))))
            for i, mesh in enumerate((dense, expert, vocab))
        ])
        leaves = {"adamw": OptimizerLeaf(torch.optim.AdamW, [{"params": list(model), "lr": 0.01, "foreach": False}])}
        opt = build_sharded_optimizer(model, leaves, replica_dedup={"dedup_size": settings})
        group_sizes = {
            part.shard.name: len(transfer.domain.ranks)
            for transfer in opt.replica_sync.batches["adamw"] for part in transfer.parts()
        }
        assert [group_sizes[str(i)] for i in range(3)] == expected, f"Expected {expected}, got {group_sizes}"
        for param in model:
            param.grad = distribute_tensor(data + 1, param.device_mesh, param.placements)
        opt.step()
        results.append(model)
    for model in results[:-1]:
        _assert_same(model, results[-1])
    _check_muon_replica_limit(dense, expert, vocab)


def _check_muon_replica_limit(dense, expert, vocab) -> None:
    """Compare the Muon compatibility argument with explicit sizes on the same mixed chain."""
    data = torch.arange(32, dtype=torch.float32).view(8, 4) * 0.01
    for limit, other, expected in ((4, 2, [4, 2, 4]), (2, 4, [2, 2, 2])):
        results = []
        settings_by_domain = dict(zip(("dense", "expert", "vocab"), expected))
        mixed = {"dense": -1, "vocab": 4} if limit == 4 else {"dense": 2, "vocab": 2}
        for hint, settings in ((limit, {}), (None, settings_by_domain), (other, mixed)):
            model = nn.ParameterList([
                nn.Parameter(distribute_tensor(data + i, mesh, (Replicate(), Shard(0))))
                for i, mesh in enumerate((dense, expert, vocab))
            ])
            chain = get_hyper_optimizer(
                model, muon_params=[{"params": [model[0]], "lr": 0.01}],
                adamw_params=[{"params": list(model)[1:], "lr": 0.01}],
                muon_kwargs={"muon_hsdp_replicate_count": hint},
            )
            opt = ShardedOptimizer(chain, ReplicaDedupConfig(dedup_size=settings), fp32=False)
            sizes = {
                part.shard.name: len(transfer.domain.ranks)
                for batch in opt.replica_sync.batches.values() for transfer in batch for part in transfer.parts()
            }
            assert [sizes[str(i)] for i in range(3)] == expected, f"Expected {expected}, got {sizes}"
            for param in model:
                param.grad = distribute_tensor(data + 1, param.device_mesh, param.placements)
            with SkipDTensorDispatch(no_skip={torch.zeros_like}):
                opt.step()
            results.append(model)
        _assert_same(results[0], results[1])
        _assert_same(results[0], results[2])


def _whole_adamw() -> None:
    """Check a third-party whole-parameter integration against native Torch AdamW."""
    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("replicate", "shard"))
    data = torch.arange(32, dtype=torch.float32).view(8, 4).bfloat16()
    model = nn.ParameterList([
        nn.Parameter(distribute_tensor(data + i, mesh, (Replicate(), Shard(i)))) for i in range(2)
    ])
    policy = ShardingPolicy("whole", {
        "exp_avg": StateSpec.like_parameter(),
        "exp_avg_sq": StateSpec.like_parameter(),
        "step": StateSpec.scalar_per_parameter(torch.float32),
    })
    groups = [{"params": list(model), "lr": 0.01, "foreach": False}]
    leaves = {"vendor": OptimizerLeaf(torch.optim.AdamW, groups, policy)}
    opt = build_sharded_optimizer(model, leaves, fp32_main_params=True)
    reference = nn.ParameterList([nn.Parameter(p.to_local().detach().float()) for p in model])
    baseline = torch.optim.AdamW(reference.parameters(), lr=0.01, foreach=False)
    for param, expected in zip(model, reference):
        param.grad = distribute_tensor(data + 1, mesh, param.placements)
        expected.grad = param.grad.to_local().float()
    opt.step()
    baseline.step()
    assert len(_local_params(opt)) == 1
    for actual, expected in zip(model, reference):
        torch.testing.assert_close(actual.to_local(), expected.bfloat16(), rtol=0, atol=0)


def test_replica_restart() -> None:
    """Compare twenty continuous steps with ten steps, restart and ten more steps."""
    rank = init_dist_gloo()
    try:
        with tempfile.TemporaryDirectory() as folder:
            shared = [folder if rank == 0 else None]
            dist.broadcast_object_list(shared)
            _restart(os.path.join(shared[0], "sync"), False)
            _restart(os.path.join(shared[0], "async"), True)
            _mesh_updates("cpu", os.path.join(shared[0], "mesh"))
            _mixed_replica_axes()
            _whole_adamw()
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _hsdp_step(model: nn.Module, opt, inputs: torch.Tensor) -> torch.Tensor:
    """Run a forward and backward pass, apply the update and return the detached loss."""
    loss = model(inputs).float().square().mean()
    loss.backward()
    with SkipDTensorDispatch(no_skip={torch.zeros_like}):
        opt.step()
    opt.zero_grad()
    return loss.detach()


def _hsdp_training(device: str, replica_overlap: bool = False) -> None:
    """Use rank-dependent samples and the real HSDP gradient-reduction hooks."""
    mesh = init_device_mesh(device, (2, 2), mesh_dim_names=("replicate", "shard"))
    policy = MixedPrecisionPolicy(reduce_dtype=torch.float32, apply_grad_on_fp32_main_grad=True)

    def build(enable_overlap: bool):
        # Vary only one communication path per comparison.
        shard_overlap = replica_overlap or enable_overlap
        torch.manual_seed(15)
        model = nn.Sequential(*(nn.Linear(128, 128) for _ in range(8))).to(device, dtype=torch.bfloat16)
        if replica_overlap:
            for layer in model:
                fully_shard(layer, mesh=mesh, mp_policy=policy)
            model[0].set_modules_to_forward_prefetch([model[1]])
        fully_shard(model, mesh=mesh, mp_policy=policy)
        leaves = {
            "muon": OptimizerLeaf(lambda groups: Muon(groups, overlap_shard_comm=shard_overlap),
                                  [{"params": [layer.weight for layer in model], "lr": 0.001}]),
            "adamw": OptimizerLeaf(AdamW, [{"params": [layer.bias for layer in model], "lr": 0.001}]),
        }
        overlap = replica_overlap and enable_overlap
        opt = build_sharded_optimizer(
            model, leaves, fp32_main_params=True,
            replica_dedup={"overlap_dedup_gather": overlap},
        )
        local = sum(to_local_if_dtensor(p).numel() for p in model.parameters())
        owned = sum(to_local_if_dtensor(p).numel() for p in _local_params(opt))
        assert owned * 2 == local, f"Unexpected master storage, local={local}, owned={owned}"
        return model, opt

    reference, candidate = build(False), build(True)
    for step in range(5):
        torch.manual_seed(100 * step + dist.get_rank())
        inputs = torch.randn(16, 128, device=device, dtype=torch.bfloat16)
        expected = _hsdp_step(*reference, inputs)
        actual = _hsdp_step(*candidate, inputs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Read every local shard immediately, without a snapshot or another forward.
        _assert_same(candidate[0], reference[0])


def _flat_embedding_training(device: str) -> None:
    """Read an uneven BF16 embedding immediately after three gathers in one step."""
    mesh = init_device_mesh(device, (2, 2), mesh_dim_names=("fsdp_replicate", "fsdp_shard"))
    policy = MixedPrecisionPolicy(reduce_dtype=torch.float32, apply_grad_on_fp32_main_grad=True)

    def build(overlap: bool):
        torch.manual_seed(15)
        model = nn.Sequential(nn.Embedding(8194, 257)).to(device, dtype=torch.bfloat16)
        fully_shard(model[0], mesh=mesh, mp_policy=policy)
        fully_shard(model, mesh=mesh, mp_policy=policy)
        leaves = {"adamw": OptimizerLeaf(AdamW, [{"params": list(model.parameters()), "lr": 0.001}])}
        opt = build_sharded_optimizer(
            model, leaves, fp32_main_params=True,
            replica_dedup={
                "dedup_size": {"dense": -1 if overlap else 1},
                "overlap_dedup_gather": overlap,
                "bucket_size_mib": 1,
            },
        )
        return model, opt

    reference, candidate = build(False), build(True)
    scheduler = candidate[1].replica_sync
    transfers = scheduler.batches["adamw"]
    assert len(_local_params(candidate[1])) == 1
    assert len(transfers) == 3
    expected, actual = [], []
    for step in range(3):
        ids = (torch.arange(1024, device=device) * 257 + step * 17 + dist.get_rank()) % 8194
        expected.append(_hsdp_step(*reference, ids))
        actual.append(_hsdp_step(*candidate, ids))
        _assert_same(candidate[0], reference[0])
    torch.testing.assert_close(torch.stack(actual), torch.stack(expected), rtol=0, atol=0)


def _muon_pipeline_restart(device: str, folder: str) -> None:
    """Load a single logical Muon into staged execution and back, including empty owner stages."""
    mesh = init_device_mesh(device, (2, 2), mesh_dim_names=("replicate", "shard"))

    def build(staged: bool) -> tuple:
        """Create matching logical groups with one or four stages."""
        torch.manual_seed(42)
        # Different widths keep the NS inputs independent of packing across stages.
        model = nn.ParameterList([
            nn.Parameter(distribute_tensor(torch.randn(32, width, device=device).bfloat16(),
                                           mesh, (Replicate(), Shard(0))))
            for width in (32, 34, 36, 38)
        ])
        instances = []

        def make_muon(groups: list[dict]) -> Muon:
            """Capture the logical optimizer and each worker created by its factory."""
            optimizer = Muon(groups, overlap_shard_comm=True)
            instances.append(optimizer)
            return optimizer

        leaf = OptimizerLeaf(make_muon, [{"params": list(model), "lr": 0.01}])
        with patch.object(ReplicaDedupConfig, "bucket_size_bytes", return_value=2048), \
                patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather:
            opt = build_sharded_optimizer(model, {"muon": leaf}, fp32_main_params=True,
                                          replica_dedup={"overlap_dedup_gather": staged})
        assert gather.call_count == 1, "Muon workers must reuse the logical optimizer's shard shapes"
        if staged:
            scheduler = opt.replica_sync
            assert scheduler.overlap
            assert len(scheduler.batches) == 4
            logical, *workers = instances
            assert logical is opt.optimizers_dict["muon"]
            assert len(workers) == len(scheduler.batches)
            metadata = logical.shard_metadata
            for worker in workers:
                for param in worker.param_groups[0]["params"]:
                    assert worker.shard_metadata[param] is metadata[param]
        return model, opt

    def update(model: nn.ParameterList, opt: torch.optim.Optimizer, step: int) -> None:
        """Apply a deterministic update and check the public step counter."""
        torch.manual_seed(71 + step)
        for param in model:
            grad = torch.randn(param.shape, device=device).bfloat16()
            param.grad = distribute_tensor(grad, mesh, param.placements)
        with SkipDTensorDispatch(no_skip={torch.zeros_like}):
            opt.step()
        opt.zero_grad()
        assert opt.param_groups[0]["step"] == step + 1

    reference = build(False)
    candidate = build(False)
    for step in range(6):
        if step in (2, 4):
            path = os.path.join(folder, str(step))
            dcp.save({"optimizer": candidate[1].state_dict()}, checkpoint_id=path, enable_consistency_check=True)
            candidate = build(step == 2)
            payload = {"optimizer": candidate[1].load_template()}
            dcp.load(payload, checkpoint_id=path)
            candidate[1].load_state_dict(payload["optimizer"])
            _assert_same(candidate[0], reference[0])
        update(*reference, step)
        update(*candidate, step)
        _assert_same(candidate[0], reference[0])
        expected = reference[1].state_dict()["state"]
        actual = candidate[1].state_dict()["state"]
        assert actual.keys() == expected.keys()
        for name, state in expected.items():
            torch.testing.assert_close(actual[name]["momentum_buffer"], state["momentum_buffer"], rtol=0, atol=0)


def _third_party_flat_pipeline(device: str) -> None:
    """Check an uneven, multi-bucket SGD interval and locally empty stages on four ranks."""
    params = nn.ParameterList([
        nn.Parameter(torch.arange(size, device=device, dtype=torch.float32)) for size in (41, 3, 7, 2, 6)
    ])
    reference = nn.ParameterList([nn.Parameter(p.detach().clone()) for p in params])
    baseline = torch.optim.SGD(reference, lr=0.125, momentum=0.5)
    policy = ShardingPolicy("flat", {"momentum_buffer": StateSpec.like_parameter()},
                            supports_staged_step=True)
    leaf = OptimizerLeaf(torch.optim.SGD, [{"params": list(params), "lr": 0.125, "momentum": 0.5}], policy)
    groups = {name: dist.group.WORLD for name, _ in params.named_parameters()}
    with patch.object(ReplicaDedupConfig, "bucket_size_bytes", return_value=48):
        opt = build_sharded_optimizer(params, {"vendor": leaf}, replica_groups=groups)
    assert opt.replica_sync.overlap and len(opt.replica_sync.batches) > 1
    for step in range(3):
        for actual, expected in zip(params, reference):
            actual.grad = expected.grad = torch.full_like(actual, step + 1)
        opt.step()
        baseline.step()
        _assert_same(params, reference)
        for state in opt.optimizers_dict["vendor"].state.values():
            assert torch.all(state["momentum_buffer"] == (1, 2.5, 4.25)[step])


def test_replica_device_shard_overlap() -> None:
    """Check post-step replica sync with shard-axis scheduling enabled."""
    device = "cuda" if torch.cuda.is_available() else "npu"
    getattr(torch, device).set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if device == "cuda" else "hccl")
    try:
        _mesh_updates(device)
        _hsdp_training(device)
        _hsdp_training(device, replica_overlap=True)
        _flat_embedding_training(device)
        _third_party_flat_pipeline(device)
        with tempfile.TemporaryDirectory() as folder:
            shared = [folder if dist.get_rank() == 0 else None]
            dist.broadcast_object_list(shared)
            _muon_pipeline_restart(device, shared[0])
            dist.barrier()
    finally:
        dist.destroy_process_group()
