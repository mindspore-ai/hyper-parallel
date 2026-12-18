# Copyright 2026 X-Square-Robot
# Copyright 2026 Huawei Technologies Co., Ltd (modifications)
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
# Derived from X-Square-Robot/wall-wm: wall_wm/utils/io.py
# Modified by Huawei Technologies Co., Ltd. for HyperParallel integration.
# See ../NOTICE.txt and ../THIRD_PARTY_NOTICES.txt for provenance and third-party terms.
"""Weight loading, checkpoint identification, and deferred initialization helpers."""

from contextlib import contextmanager
import hashlib
import os

from safetensors.torch import load_file as load_safetensors
import torch


def load_state_dict(file_path, torch_dtype=None, device="cpu"):
    """Load model weights from file(s).

    Supports .safetensors, .bin, .pt, .pth formats. Accepts a single path
    or a list of paths (weights are merged).

    Args:
        file_path: Weight file path or list of paths.
        torch_dtype: Target data type (only converts float types).
        device: Target device.

    Returns:
        State dict mapping parameter names to tensors.
    """
    if isinstance(file_path, list):
        state_dict = {}
        for path in file_path:
            state_dict.update(
                load_state_dict(path, torch_dtype=torch_dtype, device=device)
            )
        return state_dict

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Model file not found: {file_path}")

    if file_path.endswith(".safetensors"):
        state_dict = load_safetensors(file_path, device=str(device))
    else:
        state_dict = torch.load(file_path, map_location=device, weights_only=True)

    if torch_dtype is not None:
        state_dict = {
            k: (
                v.to(torch_dtype)
                if v.dtype in [torch.float32, torch.float16, torch.bfloat16]
                else v
            )
            for k, v in state_dict.items()
        }

    return state_dict


def convert_state_dict_keys_to_single_str(state_dict, with_shape=True):
    """Convert state_dict keys to a single string for hashing."""
    keys = []
    for key, value in state_dict.items():
        if isinstance(key, str):
            if isinstance(value, torch.Tensor):
                if with_shape:
                    shape = "_".join(map(str, list(value.shape)))
                    keys.append(key + ":" + shape)
                keys.append(key)
            elif isinstance(value, dict):
                keys.append(
                    key
                    + "|"
                    + convert_state_dict_keys_to_single_str(
                        value, with_shape=with_shape
                    )
                )
    keys.sort()
    return ",".join(keys)


def hash_state_dict_keys(state_dict, with_shape=True):
    """Calculate MD5 hash of state_dict keys to identify model configuration."""
    keys_str = convert_state_dict_keys_to_single_str(state_dict, with_shape=with_shape)
    return hashlib.md5(keys_str.encode("UTF-8")).hexdigest()


@contextmanager
def init_weights_on_device(device=torch.device("meta"), include_buffers=False):
    """Context manager to initialize model parameters on specified device."""
    old_register_parameter = torch.nn.Module.register_parameter
    if include_buffers:
        old_register_buffer = torch.nn.Module.register_buffer

    def register_empty_parameter(module, name, param):
        old_register_parameter(module, name, param)
        if param is not None:
            param_cls = type(module._parameters[name])
            kwargs = module._parameters[name].__dict__
            kwargs["requires_grad"] = param.requires_grad
            module._parameters[name] = param_cls(
                module._parameters[name].to(device), **kwargs
            )

    def register_empty_buffer(module, name, buffer, persistent=True):
        old_register_buffer(module, name, buffer, persistent=persistent)
        if buffer is not None:
            module._buffers[name] = module._buffers[name].to(device)

    def patch_tensor_constructor(fn):
        def wrapper(*args, **kwargs):
            kwargs["device"] = device
            return fn(*args, **kwargs)

        return wrapper

    if include_buffers:
        tensor_constructors_to_patch = {
            name: getattr(torch, name) for name in ["empty", "zeros", "ones", "full"]
        }
    else:
        tensor_constructors_to_patch = {}

    try:
        torch.nn.Module.register_parameter = register_empty_parameter
        if include_buffers:
            torch.nn.Module.register_buffer = register_empty_buffer
        for name in tensor_constructors_to_patch:
            setattr(torch, name, patch_tensor_constructor(getattr(torch, name)))
        yield
    finally:
        torch.nn.Module.register_parameter = old_register_parameter
        if include_buffers:
            torch.nn.Module.register_buffer = old_register_buffer
        for name, old_fn in tensor_constructors_to_patch.items():
            setattr(torch, name, old_fn)
