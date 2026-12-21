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
"""Read the original SuperFlickr Parquet shards for DeepSeek-V4.1 image-caption training."""

import base64
import traceback
import weakref
from pathlib import Path
from typing import Any

import torch
from datasets import Image, load_dataset

from hyper_parallel.data.batching import OmniPackingLoader
from hyper_parallel.data.omni.build_dataset import _OmniMappingDataset
from hyper_parallel.data.omni.omni_transform import OmniDataTransform


def _image_caption(batch: dict[str, list]) -> dict[str, list[str]]:
    """Expose original image bytes as data URLs only for the requested rows."""
    images = []
    for image, caption in zip(batch["image"], batch["response"], strict=True):
        if not image or not image.get("bytes") or not isinstance(caption, str) or not caption.strip():
            raise ValueError("SuperFlickr requires image.bytes and a nonempty response")
        encoded = base64.b64encode(image["bytes"]).decode("ascii")
        images.append(f"data:application/octet-stream;base64,{encoded}")
    return {"image": images, "caption": batch["response"]}


def build_dataset(
    *, data_path: str, data_config: dict[str, Any], transform: OmniDataTransform, training_config: Any,
) -> _OmniMappingDataset:
    """Feed shuffled SuperFlickr records to the native Omni packing and encoding lifecycle.

    Args:
        data_path: SuperFlickr root containing data/train-*.parquet.
        data_config: Shared packing limit and optional local Hugging Face cache directory.
        transform: DeepSeek-V4.1 pretraining transform constructed by VLMTrainer.
        training_config: Trainer settings providing a common shuffle seed across CP ranks.
    """
    shards = sorted(str(path) for path in (Path(data_path) / "data").glob("train-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No SuperFlickr training shards under {data_path}/data")
    source = load_dataset("parquet", data_files=shards, split="train", cache_dir=data_config.get("cache_dir"))
    source = source.cast_column("image", Image(decode=False))
    seed = training_config.seed if training_config.seed is not None else 42
    source = source.shuffle(seed=seed).with_transform(_image_caption)
    return _OmniMappingDataset(source, transform)


class SuperFlickrLoader(OmniPackingLoader):
    """Encode source images concurrently, retaining the ordered Omni packing policy."""

    def __init__(self, dataset: Any, batch_sampler: Any = None, collate_fn: Any = None, *, batch_size: int,
                 max_seq_len: int, dp_world_size: int | None = None, min_buffered_samples: int = 64,
                 sampler_type: str = "single", seed: int = 42, **kwargs: Any) -> None:
        """Use four CPU workers for JPEG decoding and caption tokenization."""
        super().__init__(dataset, batch_sampler, collate_fn, batch_size=batch_size, max_seq_len=max_seq_len,
                         dp_world_size=dp_world_size, min_buffered_samples=min_buffered_samples,
                         sampler_type=sampler_type, seed=seed, num_workers=4, prefetch_factor=4, **kwargs)


def _pack_batches(loader, child, parent):
    """Serve one CPU-only packed batch and its matching cursor per request."""
    parent.close()
    try:
        torch.set_num_threads(1)
        batches = OmniPackingLoader.__iter__(loader)
        while child.recv():
            try:
                batch = next(batches)
            except StopIteration:
                child.send(("end", None))
                return
            child.send(("batch", (batch, OmniPackingLoader.state_dict(loader))))
    except (EOFError, BrokenPipeError):
        return
    except Exception:
        child.send(("error", traceback.format_exc()))
    finally:
        child.close()


class IsolatedSuperFlickrLoader(SuperFlickrLoader):
    """Keep the four ordered source workers and assemble complete packs outside the trainer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._delivered = None
        self._stream = None

    def __iter__(self):
        if self._elastic_streams is not None:
            return super().__iter__()
        if self.repeat:
            live = self._stream() if self._stream is not None else None
            if live is not None:
                return live
            if self._delivered is not None:
                super().load_state_dict(self._delivered)
        # Match the Linux source loader's worker context. Only CPU operations run in this process.
        ctx = torch.multiprocessing.get_context("fork")
        parent, child = ctx.Pipe()
        worker = ctx.Process(target=_pack_batches, args=(self, child, parent))
        worker.start()
        child.close()
        self.resume_pending = False
        self._delivered = None
        iterator = self._receive(parent, worker)
        # A strong reference here would keep the process alive after prefetch stops.
        self._stream = weakref.ref(iterator)
        return iterator

    def _receive(self, parent, worker):
        try:
            while True:
                parent.send(True)
                kind, payload = parent.recv()
                if kind == "end":
                    return
                if kind == "error":
                    raise RuntimeError(payload)
                batch, self._delivered = payload
                yield batch
        finally:
            self._stream = None
            parent.close()
            worker.join(timeout=5)
            if worker.is_alive():
                worker.terminate()
                worker.join()

    def state_dict(self):
        """Report the cursor paired with the last delivered pack, excluding any lookahead."""
        return self._delivered if self._delivered is not None else super().state_dict()

    def load_state_dict(self, checkpoint_state):
        """Restore before starting the next CPU iterator."""
        super().load_state_dict(checkpoint_state)
        self._delivered = None
        self._stream = None
