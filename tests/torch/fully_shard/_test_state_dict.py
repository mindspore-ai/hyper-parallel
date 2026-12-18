# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""state_dict / load_state_dict tests for fully_shard.

Verified scenarios:
  T1 (2-card): state_dict returns DTensor with correct global shape
  T2 (2-card): load_state_dict with hyper DTensor (copy + assign)
  T3 (2-card): load_state_dict with torch Tensor (local shard + global)
  T4 (4-card): train -> save -> load(DTensor + Tensor) -> continue training
  T5 (8-card): full training round-trip (DTensor + local + global)
  T6 (8-card): get_model_state_dict sharded (default options)
  T7 (8-card): get_model_state_dict full + cpu_offload
  T8 (8-card): get_model_state_dict ignore_frozen_params
  T9 (8-card): get_model_state_dict sharded + cpu_offload
  T10 (1-card): _to_dtype_if_needed cast / no-op
  T11 (8-card): meta init -> load_state_dict -> backward (requires_grad regression)
"""

# pylint: disable=C0413
import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions
import torch_npu  # pylint: disable=W0611

from hyper_parallel import init_device_mesh, SkipDTensorDispatch
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.fully_shard.api import fully_shard, get_model_state_dict, set_model_state_dict
from hyper_parallel.core.fully_shard.hsdp_state import _to_dtype_if_needed
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from tests.torch.common_net import FullyShardTestNet
from tests.torch.utils import init_dist

# --------------- constants ---------------
HIDDEN = 32
LAYERS = 2
BATCH = 4
MP = MixedPrecisionPolicy(
    param_dtype=torch.float32,
    reduce_dtype=torch.float32,
    output_dtype=torch.float32,
    cast_forward_inputs=True,
)


# --------------- helpers ---------------
def _rank():
    return dist.get_rank()


def _make_model(num_cards):
    """Create fully_shard wrapped FullyShardTestNet."""
    mesh = init_device_mesh(
        device_type="npu", mesh_shape=(num_cards,), mesh_dim_names=("dp",),
    )
    model = FullyShardTestNet(HIDDEN, LAYERS, has_bias=False)
    for dense_layer in model.dense_layers.layers:
        fully_shard(
            dense_layer, mesh=mesh, reshard_after_forward=True, mp_policy=MP,
        )
    fully_shard(model, mesh=mesh, reshard_after_forward=True, mp_policy=MP)
    return model


def _train_step(model, x, lr=0.01):
    """One SGD training step, returns loss value."""
    with SkipDTensorDispatch():
        loss = model(x)
        loss.backward(torch.ones_like(loss))
        for p in model.parameters():
            if p.grad is not None:
                p.data.add_(p.grad, alpha=-lr)
            p.grad = None
    return loss.item()


def _forward_val(model, x):
    """Forward pass, return scalar value."""
    with SkipDTensorDispatch():
        return model(x).item()


def _to_local_sd(sd):
    """Extract local shard tensors from state_dict."""
    return {
        k: v._local_tensor.clone() if isinstance(v, DTensor) else v.clone()
        for k, v in sd.items()
    }


def _to_full_sd(sd):
    """Extract global full tensors from state_dict."""
    return {
        k: v.full_tensor().clone() if isinstance(v, DTensor) else v.clone()
        for k, v in sd.items()
    }


def _assert_all_dtensor(model, tag=""):
    """Assert every parameter is a DTensor."""
    for name, p in model.named_parameters():
        assert isinstance(p, DTensor), f"{tag}: '{name}' is not DTensor"


def _assert_fwd_match(fwd_expected, fwd_actual, tag="", tol=1e-4):
    """Assert forward values match within tolerance."""
    diff = abs(fwd_expected - fwd_actual)
    assert diff < tol, (
        f"{tag}: expected {fwd_expected}, got {fwd_actual}, diff={diff}"
    )


# =====================================================================
# T1 (2-card): state_dict returns DTensor with global shape
# =====================================================================
def test_t1_state_dict_2cards():
    """After fully_shard, state_dict() returns DTensors with global shape."""
    init_dist()
    num_cards = 2
    model = _make_model(num_cards)
    sd = model.state_dict()

    assert len(sd) > 0, "state_dict is empty"
    for key, val in sd.items():
        assert isinstance(val, DTensor), f"sd[{key}] should be DTensor"
        assert tuple(val.shape) == tuple(val.size()), (
            f"sd[{key}]: .shape != .size()"
        )
        # Sharded dim: global[0] should be num_cards * local[0]
        local_dim0 = val._local_tensor.shape[0]
        global_dim0 = val.shape[0]
        assert global_dim0 == local_dim0 * num_cards, (
            f"sd[{key}]: global[0]={global_dim0} != local[0]*{num_cards}="
            f"{local_dim0 * num_cards}"
        )

    print(f"[rank{_rank()}] T1 PASS: state_dict has {len(sd)} DTensor entries")


# =====================================================================
# T2 (2-card): load_state_dict with hyper DTensor (copy + assign)
# =====================================================================
def test_t2_load_dtensor_2cards():
    """load_state_dict with hyper DTensor: both copy and assign paths."""
    init_dist()
    torch.manual_seed(42 + _rank())
    model_a = _make_model(2)
    x = torch.randn(BATCH, HIDDEN).npu()
    _train_step(model_a, x)
    fwd_a = _forward_val(model_a, x)
    sd = model_a.state_dict()

    # copy path (assign=False)
    model_b = _make_model(2)
    model_b.load_state_dict(sd)
    _assert_fwd_match(fwd_a, _forward_val(model_b, x), "DTensor copy")
    _assert_all_dtensor(model_b, "DTensor copy")

    # assign path (assign=True)
    model_c = _make_model(2)
    model_c.load_state_dict(sd, assign=True)
    _assert_fwd_match(fwd_a, _forward_val(model_c, x), "DTensor assign")
    _assert_all_dtensor(model_c, "DTensor assign")

    print(f"[rank{_rank()}] T2 PASS: DTensor load (copy + assign)")


# =====================================================================
# T3 (2-card): load_state_dict with torch Tensor (local + global)
# =====================================================================
def test_t3_load_tensor_2cards():
    """load_state_dict with plain torch.Tensor: local shard and global."""
    init_dist()
    torch.manual_seed(42 + _rank())
    model_a = _make_model(2)
    x = torch.randn(BATCH, HIDDEN).npu()
    _train_step(model_a, x)
    fwd_a = _forward_val(model_a, x)
    sd = model_a.state_dict()

    # --- local shard tensors ---
    local_sd = _to_local_sd(sd)

    model_b = _make_model(2)
    model_b.load_state_dict(local_sd)
    _assert_fwd_match(fwd_a, _forward_val(model_b, x), "local copy")

    model_c = _make_model(2)
    model_c.load_state_dict(local_sd, assign=True)
    _assert_fwd_match(fwd_a, _forward_val(model_c, x), "local assign")
    _assert_all_dtensor(model_c, "local assign")

    # --- global full tensors ---
    full_sd = _to_full_sd(sd)

    model_d = _make_model(2)
    model_d.load_state_dict(full_sd)
    _assert_fwd_match(fwd_a, _forward_val(model_d, x), "global copy")

    model_e = _make_model(2)
    model_e.load_state_dict(full_sd, assign=True)
    _assert_fwd_match(fwd_a, _forward_val(model_e, x), "global assign")
    _assert_all_dtensor(model_e, "global assign")

    print(f"[rank{_rank()}] T3 PASS: Tensor load (local + global, copy + assign)")


# =====================================================================
# T3b (2-card): load from single-NPU vanilla state_dict
# =====================================================================
def test_t3b_load_single_npu_checkpoint():
    """Simulate: single-NPU model saved with save(), loaded into fully_shard model.

    This is the real-world scenario:
        1. Train on 1 NPU, save(model.state_dict(), "ckpt.pt")
        2. Load on N NPUs: model = fully_shard(Model());
           model.load_state_dict(load("ckpt.pt"))
    """
    init_dist()
    num_cards = 2

    # Phase 1: vanilla (non-sharded) model — params are plain Tensor on NPU
    torch.manual_seed(123)
    vanilla = FullyShardTestNet(HIDDEN, LAYERS, has_bias=False)
    vanilla_sd = {k: v.clone().detach() for k, v in vanilla.state_dict().items()}
    for k, v in vanilla_sd.items():
        assert not isinstance(v, DTensor), f"vanilla sd[{k}] should be plain Tensor"
        assert v.is_npu, f"vanilla sd[{k}] should be on NPU"

    x = torch.randn(BATCH, HIDDEN).npu()
    with torch.no_grad():
        ref_fwd = vanilla(x).item()

    # Phase 2: load global Tensor into fully_shard model
    model_a = _make_model(num_cards)
    model_a.load_state_dict(vanilla_sd)
    _assert_all_dtensor(model_a, "vanilla copy")
    _assert_fwd_match(ref_fwd, _forward_val(model_a, x), "vanilla copy")

    model_b = _make_model(num_cards)
    model_b.load_state_dict(vanilla_sd, assign=True)
    _assert_all_dtensor(model_b, "vanilla assign")
    _assert_fwd_match(ref_fwd, _forward_val(model_b, x), "vanilla assign")

    # Phase 3: continue training after load
    fwd_before = _forward_val(model_a, x)
    for _ in range(3):
        _train_step(model_a, x)
    fwd_after = _forward_val(model_a, x)
    assert fwd_before != fwd_after, "training had no effect after vanilla load"
    _assert_all_dtensor(model_a, "vanilla after train")

    print(f"[rank{_rank()}] T3b PASS: single-NPU checkpoint load + continue training")


# =====================================================================
# T4 (4-card): full training round-trip
# =====================================================================
def test_t4_roundtrip_4cards():
    """Train -> save -> load(DTensor + Tensor) -> continue training."""
    init_dist()
    assert dist.get_world_size() >= 4, "T4 requires 4+ cards"
    torch.manual_seed(2026 + _rank())

    model = _make_model(4)
    x = torch.randn(BATCH, HIDDEN).npu()

    # Phase 1: train 3 steps
    for _ in range(3):
        _train_step(model, x)
    fwd_trained = _forward_val(model, x)
    sd = model.state_dict()

    # Phase 2: load hyper DTensor, verify, continue training
    # assign=True shares checkpoint storage; snapshot the other restore branch
    # before resumed training mutates those tensors.
    local_sd = _to_local_sd(sd)
    model2 = _make_model(4)
    model2.load_state_dict(sd, assign=True)
    _assert_fwd_match(fwd_trained, _forward_val(model2, x), "DTensor load")
    for _ in range(2):
        _train_step(model2, x)
    assert _forward_val(model2, x) != fwd_trained, "training had no effect after DTensor load"
    _assert_all_dtensor(model2, "DTensor round-trip")

    # Phase 3: load torch Tensor (local shard), verify, continue training
    model3 = _make_model(4)
    model3.load_state_dict(local_sd, assign=True)
    _assert_fwd_match(fwd_trained, _forward_val(model3, x), "Tensor load")
    for _ in range(2):
        _train_step(model3, x)
    assert _forward_val(model3, x) != fwd_trained, "training had no effect after Tensor load"
    _assert_all_dtensor(model3, "Tensor round-trip")

    print(f"[rank{_rank()}] T4 PASS: 4-card round-trip (DTensor + Tensor)")


# =====================================================================
# T5 (8-card): full training round-trip
# =====================================================================
def test_t5_roundtrip_8cards():
    """Full training round-trip on 8 cards: DTensor + local + global."""
    init_dist()
    assert dist.get_world_size() >= 8, "T5 requires 8 cards"
    torch.manual_seed(2026 + _rank())

    model = _make_model(8)
    x = torch.randn(BATCH, HIDDEN).npu()

    # Phase 1: train 3 steps
    for _ in range(3):
        _train_step(model, x)
    fwd_trained = _forward_val(model, x)
    sd = model.state_dict()

    # Phase 2: load hyper DTensor
    model2 = _make_model(8)
    model2.load_state_dict(sd, assign=True)
    _assert_fwd_match(fwd_trained, _forward_val(model2, x), "DTensor")

    # Phase 3: load torch Tensor (local shard)
    local_sd = _to_local_sd(sd)
    model3 = _make_model(8)
    model3.load_state_dict(local_sd)
    _assert_fwd_match(fwd_trained, _forward_val(model3, x), "local Tensor")

    # Phase 4: load torch Tensor (global full)
    full_sd = _to_full_sd(sd)
    model4 = _make_model(8)
    model4.load_state_dict(full_sd, assign=True)
    _assert_fwd_match(fwd_trained, _forward_val(model4, x), "global Tensor")

    # Continue training on loaded model
    for _ in range(2):
        _train_step(model4, x)
    assert _forward_val(model4, x) != fwd_trained, "training had no effect"
    _assert_all_dtensor(model4, "8-card round-trip")

    print(f"[rank{_rank()}] T5 PASS: 8-card round-trip (DTensor + local + global)")


# =====================================================================
# T6 (8-card): get_model_state_dict sharded (default options)
# =====================================================================
def test_t6_get_model_sd_sharded():
    """get_model_state_dict with default options returns sharded DTensors."""
    init_dist()
    torch.manual_seed(42 + _rank())
    model = _make_model(4)
    x = torch.randn(BATCH, HIDDEN).npu()
    _train_step(model, x)

    sd = get_model_state_dict(model)
    ref_sd = model.state_dict()

    assert set(sd.keys()) == set(ref_sd.keys()), (
        f"key mismatch: {set(sd.keys()) ^ set(ref_sd.keys())}"
    )
    for key, val in sd.items():
        assert isinstance(val, DTensor), f"sd[{key}] should be DTensor"
        ref_val = ref_sd[key]
        assert tuple(val.shape) == tuple(ref_val.shape), (
            f"sd[{key}]: shape mismatch {val.shape} vs {ref_val.shape}"
        )

    print(f"[rank{_rank()}] T6 PASS: get_model_state_dict sharded (default)")


# =====================================================================
# T7 (8-card): get_model_state_dict full + cpu_offload
# =====================================================================
def test_t7_get_model_sd_full_cpu():
    """get_model_state_dict with full_state_dict=True, cpu_offload=True."""
    init_dist()
    torch.manual_seed(42 + _rank())
    num_cards = 4
    model = _make_model(num_cards)
    x = torch.randn(BATCH, HIDDEN).npu()
    _train_step(model, x)

    opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
    sd = get_model_state_dict(model, options=opts)

    if _rank() == 0:
        assert len(sd) > 0, "rank0 should get non-empty state_dict"
        for key, val in sd.items():
            assert isinstance(val, torch.Tensor), f"sd[{key}] should be Tensor"
            assert not isinstance(val, DTensor), f"sd[{key}] should not be DTensor"
            assert val.device == torch.device("cpu"), (
                f"sd[{key}] should be on CPU, got {val.device}"
            )
            # Full tensor: dim0 should equal global shape
            expected_dim0 = HIDDEN  # all params are (HIDDEN, HIDDEN)
            assert val.shape[0] == expected_dim0, (
                f"sd[{key}]: expected full dim0={expected_dim0}, got {val.shape[0]}"
            )
    else:
        assert len(sd) == 0, f"non-rank0 should get empty dict, got {len(sd)} keys"

    print(f"[rank{_rank()}] T7 PASS: get_model_state_dict full + cpu_offload")


# =====================================================================
# T8 (8-card): get_model_state_dict ignore_frozen_params
# =====================================================================
def test_t8_get_model_sd_ignore_frozen():
    """get_model_state_dict with ignore_frozen_params=True excludes frozen params."""
    init_dist()
    torch.manual_seed(42 + _rank())
    model = _make_model(4)

    # Freeze the first dense layer's weight
    all_params = list(model.named_parameters())
    assert len(all_params) > 1, "model should have >1 param to freeze one"
    frozen_name, frozen_param = all_params[0]
    frozen_param.requires_grad = False

    opts = StateDictOptions(ignore_frozen_params=True)
    sd = get_model_state_dict(model, options=opts)

    assert frozen_name not in sd, (
        f"frozen param '{frozen_name}' should not be in state_dict"
    )

    # All non-frozen params should still be present
    non_frozen_names = {name for name, p in all_params if p.requires_grad}
    for name in non_frozen_names:
        assert name in sd, f"non-frozen param '{name}' should be in state_dict"

    print(f"[rank{_rank()}] T8 PASS: get_model_state_dict ignore_frozen_params")


# =====================================================================
# T9 (8-card): get_model_state_dict sharded + cpu_offload
# =====================================================================
def test_t9_get_model_sd_sharded_cpu():
    """get_model_state_dict with full_state_dict=False, cpu_offload=True."""
    init_dist()
    torch.manual_seed(42 + _rank())
    model = _make_model(4)
    x = torch.randn(BATCH, HIDDEN).npu()
    _train_step(model, x)

    opts = StateDictOptions(cpu_offload=True)
    sd = get_model_state_dict(model, options=opts)

    assert len(sd) > 0, "state_dict should be non-empty"
    for key, val in sd.items():
        assert isinstance(val, DTensor), f"sd[{key}] should still be DTensor"
        local_tensor = val.to_local()
        assert local_tensor.device == torch.device("cpu"), (
            f"sd[{key}] local shard should be on CPU, got {local_tensor.device}"
        )

    print(f"[rank{_rank()}] T9 PASS: get_model_state_dict sharded + cpu_offload")


# =====================================================================
# T10 (unit): _to_dtype_if_needed
# =====================================================================
def test_t10_to_dtype_if_needed():
    """_to_dtype_if_needed: cast when dtype differs, no-op when same."""
    # Same dtype → returns same object
    t_fp32 = torch.randn(4, 4)
    result = _to_dtype_if_needed(t_fp32, torch.float32)
    assert result is t_fp32, "same dtype should return same object"

    # None dtype → returns same object
    result_none = _to_dtype_if_needed(t_fp32, None)
    assert result_none is t_fp32, "None dtype should return same object"

    # Different dtype → returns cast tensor
    result_fp16 = _to_dtype_if_needed(t_fp32, torch.float16)
    assert result_fp16 is not t_fp32, "different dtype should return new tensor"
    assert result_fp16.dtype == torch.float16, (
        f"expected float16, got {result_fp16.dtype}"
    )
    # Values should be approximately equal
    assert torch.allclose(t_fp32, result_fp16.float(), atol=1e-3), (
        "cast values should be approximately equal"
    )

    print("T10 PASS: _to_dtype_if_needed")


# =====================================================================
# T11 (8-card): meta init -> load_state_dict -> backward
# =====================================================================
def test_t11_meta_load_backward():
    """Regression: load_state_dict into meta-init model must preserve
    requires_grad so that backward does not crash with
    'element 0 of tensors does not require grad'.
    """
    init_dist()
    assert dist.get_world_size() >= 4, "T11 requires 4 cards"
    torch.manual_seed(42 + _rank())
    num_cards = 4

    # Phase 1: reference model — train and extract a global checkpoint
    model_ref = _make_model(num_cards)
    x = torch.randn(BATCH, HIDDEN).npu()
    _train_step(model_ref, x)
    fwd_ref = _forward_val(model_ref, x)
    checkpoint = _to_full_sd(model_ref.state_dict())

    # Phase 2: target model — convert DTensor params to meta (simulate
    # lazy / meta init, e.g. HuggingFace init_empty_weights)
    model = _make_model(num_cards)
    grad_flags: dict[str, bool] = {}
    for name, p in model.named_parameters():
        grad_flags[name] = p.requires_grad
        if isinstance(p, DTensor):
            meta_local = torch.empty_like(p.to_local(), device="meta")
            meta_local.requires_grad_(p.requires_grad)
            p._local_tensor = meta_local  # pylint: disable=protected-access

    # Sanity: params are now meta
    for name, p in model.named_parameters():
        if isinstance(p, DTensor):
            assert p.to_local().is_meta, f"'{name}' should be meta"

    # Phase 3: load checkpoint (hits meta materialisation path)
    model.load_state_dict(checkpoint)

    # Phase 4: requires_grad must be preserved
    for name, p in model.named_parameters():
        assert p.requires_grad == grad_flags[name], (
            f"'{name}': requires_grad changed from {grad_flags[name]} "
            f"to {p.requires_grad} after load_state_dict"
        )
        assert not p.to_local().is_meta, f"'{name}' should be materialised"

    # Phase 5: forward values should match reference
    _assert_fwd_match(fwd_ref, _forward_val(model, x), "meta load fwd")

    # Phase 6: backward must succeed (the actual reported crash)
    _train_step(model, x)

    print(f"[rank{_rank()}] T11 PASS: 8-card meta init -> load -> backward")


# =====================================================================
# T12 (4-card): set_model_state_dict + full_state_dict=True
# =====================================================================
def test_t12_set_model_sd_full():
    """set_model_state_dict with full_state_dict=True: scatter + load + train."""
    init_dist()
    torch.manual_seed(42 + _rank())
    model_a = _make_model(4)
    x = torch.randn(BATCH, HIDDEN).npu()
    _train_step(model_a, x)
    fwd_a = _forward_val(model_a, x)

    opts = StateDictOptions(full_state_dict=True)
    sd_full = get_model_state_dict(model_a, options=opts)

    model_b = _make_model(4)
    set_model_state_dict(model_b, sd_full, options=opts)

    _assert_fwd_match(fwd_a, _forward_val(model_b, x), "full set")
    _assert_all_dtensor(model_b, "full set")

    # Continue training must work
    for _ in range(2):
        _train_step(model_b, x)
    _assert_all_dtensor(model_b, "full set after train")

    print(f"[rank{_rank()}] T12 PASS: set full_state_dict")


# =====================================================================
# T13 (4-card): set_model_state_dict + full_state_dict + cpu_offload
# =====================================================================
def test_t13_set_model_sd_full_cpu():
    """cpu_offload=True must place scattered shards on NPU, not CPU.

    Uses the *real* rank0-only output of
    ``get_model_state_dict(full_state_dict=True, cpu_offload=True)`` (rank0 gets
    a full CPU state dict, every other rank gets ``{}``). Because
    ``broadcast_from_rank0`` is not implemented yet, rank0 manually broadcasts
    each full tensor to the other ranks so the setter can scatter on every rank.
    This mirrors what the eventual broadcast implementation will do and avoids
    faking the cpu_offload scenario by holding a full tensor on every rank.
    """
    init_dist()
    torch.manual_seed(42 + _rank())
    num_cards = 4
    model_a = _make_model(num_cards)
    x = torch.randn(BATCH, HIDDEN).npu()
    _train_step(model_a, x)
    fwd_a = _forward_val(model_a, x)

    # Real getter output: rank0 -> full CPU dict, non-rank0 -> {}.
    opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
    sd_cpu = get_model_state_dict(model_a, options=opts)

    # Manually broadcast rank0's full CPU tensors to every rank so that each
    # rank can scatter locally (stand-in for broadcast_from_rank0).
    # Rank0 sends the key list and per-key shapes; other ranks allocate buffers.
    # The default backend (HCCL) cannot broadcast CPU tensors, so the broadcast
    # happens on NPU and the result is moved back to CPU to exercise the
    # cpu_offload scatter path (CPU input -> NPU shard).
    if _rank() == 0:
        meta_list = [[(key, tuple(val.shape)) for key, val in sd_cpu.items()]]
    else:
        meta_list = [None]
    dist.broadcast_object_list(meta_list, src=0)

    sd_full = {}
    for key, shape in meta_list[0]:
        if _rank() == 0:
            t_npu = sd_cpu[key].clone().npu()
        else:
            t_npu = torch.empty(*shape, device="npu")
        dist.broadcast(t_npu, src=0)
        sd_full[key] = t_npu.cpu()

    model_b = _make_model(num_cards)
    set_model_state_dict(
        model_b, sd_full,
        options=StateDictOptions(full_state_dict=True, cpu_offload=True),
    )

    # Critical: every parameter must be on NPU after cpu_offload set.
    for name, p in model_b.named_parameters():
        assert isinstance(p, DTensor), f"'{name}' should be DTensor"
        assert p.to_local().is_npu, (
            f"'{name}' should be on NPU after cpu_offload set, "
            f"got {p.to_local().device}"
        )

    _assert_fwd_match(fwd_a, _forward_val(model_b, x), "cpu_offload set")

    # Training must work after cpu_offload load.
    for _ in range(2):
        _train_step(model_b, x)
    _assert_all_dtensor(model_b, "cpu_offload after train")

    print(f"[rank{_rank()}] T13 PASS: set cpu_offload (device verified)")


# =====================================================================
# T14 (4-card): set_model_state_dict + sharded (full_state_dict=False)
# =====================================================================
def test_t14_set_model_sd_sharded():
    """set_model_state_dict with default (sharded) mode: passthrough load."""
    init_dist()
    torch.manual_seed(42 + _rank())
    model_a = _make_model(4)
    x = torch.randn(BATCH, HIDDEN).npu()
    _train_step(model_a, x)
    fwd_a = _forward_val(model_a, x)

    sd = get_model_state_dict(model_a)

    model_b = _make_model(4)
    set_model_state_dict(model_b, sd)

    _assert_fwd_match(fwd_a, _forward_val(model_b, x), "sharded set")
    _assert_all_dtensor(model_b, "sharded set")

    print(f"[rank{_rank()}] T14 PASS: set sharded")


# =====================================================================
# T15 (4-card): get -> set -> get roundtrip consistency
# =====================================================================
def test_t15_get_set_roundtrip():
    """Roundtrip: get → set → get produces identical shards and forward."""
    init_dist()
    torch.manual_seed(42 + _rank())
    model_a = _make_model(4)
    x = torch.randn(BATCH, HIDDEN).npu()
    _train_step(model_a, x)
    fwd_a = _forward_val(model_a, x)

    # Sharded roundtrip
    sd_shard = get_model_state_dict(model_a)
    model_b = _make_model(4)
    set_model_state_dict(model_b, sd_shard)
    sd_shard_b = get_model_state_dict(model_b)
    for key in sd_shard:
        a_local = sd_shard[key].to_local().clone()
        b_local = sd_shard_b[key].to_local().clone()
        assert torch.equal(a_local, b_local), (
            f"shard roundtrip mismatch on '{key}'"
        )
    _assert_fwd_match(fwd_a, _forward_val(model_b, x), "sharded roundtrip")

    # Full roundtrip
    sd_full = get_model_state_dict(model_a, options=StateDictOptions(full_state_dict=True))
    model_c = _make_model(4)
    set_model_state_dict(model_c, sd_full, options=StateDictOptions(full_state_dict=True))
    _assert_fwd_match(fwd_a, _forward_val(model_c, x), "full roundtrip")
    _assert_all_dtensor(model_c, "full roundtrip")

    print(f"[rank{_rank()}] T15 PASS: get→set roundtrip (sharded + full)")
