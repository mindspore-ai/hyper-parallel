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
"""Native GWP LeRobot dataset/transform wrapped for a HyperParallel sampler."""

from __future__ import annotations

from typing import Any

from torch.utils.data import Dataset

from hyper_parallel.data.batching import FixedBatchDataLoader
from hyper_parallel.data.dit import DiTBatch

DEFAULT_VIEW_KEYS = [
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
]


class GigaWorldPolicyDataset(Dataset):
    """Keep the native WAMLeRobotDataset + WALeRobotTransformsPretrain pipeline."""

    def __init__(
        self,
        data_path: str | list[str],
        norm_stats_path: str,
        t5_embedding_dir: str | None = None,
        t5_embedding_pattern: str = "episode_{episode_index:06d}.pt",
        t5_embedding_key: str = "t5_embedding",
        t5_load_from: str = "dir",
        t5_cfg: dict | None = None,
        t5_cache_size: int = 4096,
        video_backend: str = "pyav",
        num_frames: int = 48,
        dst_size: tuple[int, int] = (320, 384),
        fps: int = 16,
        view_keys: list[str] | None = None,
        model_action_dim: int = 32,
        delta_mask_by_embodiment_id: dict | None = None,
        robotype_to_embodiment_id: dict | None = None,
        robotype_default_embodiment_id: int = 0,
        image_cfg: dict | None = None,
        max_prompt_len: int = 64,
        subtask_prob: int = 0,
        norm_use_quantiles: bool = True,
        norm_enable_clamp: bool = False,
        data_config: dict | None = None,
        loader_options: dict | None = None,
        **runtime_kwargs: Any,
    ) -> None:
        """Build the native dataset and attach the native training transform."""
        del data_config, runtime_kwargs
        self.loader_options = dict(loader_options or {})
        unknown = self.loader_options.keys() - {"num_workers", "pin_memory", "prefetch_factor"}
        if unknown:
            raise ValueError(f"Unsupported GWP loader options: {sorted(unknown)}")
        if isinstance(data_path, str):
            data_paths = [data_path]
        else:
            data_paths = list(data_path)
        if not data_paths:
            raise ValueError("GWP dataset requires at least one data_path")
        view_keys = list(view_keys or DEFAULT_VIEW_KEYS)
        if delta_mask_by_embodiment_id is None:
            delta_mask_by_embodiment_id = {
                "0": [True, True, True, True, True, True, False, True, True, True, True, True, True, False]
            }
        if robotype_to_embodiment_id is None:
            robotype_to_embodiment_id = {"agilex": 0, "agilex_mobile": 0, "agilex_cobot_magic": 0}

        # Native imports are deferred so importing other HP families stays light.
        from world_action_model.datasets import wam_lerobot_dataset as _wam_dataset  # noqa: F401  # pylint: disable=import-outside-toplevel
        from world_action_model.transforms.wa_transforms_lerobot_pretrain import (  # pylint: disable=import-outside-toplevel
            WALeRobotTransformsPretrain,
        )
        from giga_datasets import load_dataset  # pylint: disable=import-outside-toplevel
        from giga_datasets.collators.default_collator import DefaultCollator  # pylint: disable=import-outside-toplevel

        if t5_cfg is None:
            if t5_load_from == "dir":
                t5_cfg = {
                    "t5_embedding_dir": t5_embedding_dir or f"{data_paths[0]}/t5_embedding",
                    "t5_embedding_pattern": t5_embedding_pattern,
                    "t5_embedding_key": t5_embedding_key,
                }
            else:
                raise ValueError("t5_cfg is required unless t5_load_from='dir'")
        frame_offsets = [0, num_frames // 4, num_frames // 2, (3 * num_frames) // 4, num_frames]
        data_or_config = [
            dict(
                _class_name="WAMLeRobotDataset",
                data_path=data_paths,
                data_size=None,
                delta_info={"action": num_frames},
                delta_frames={key: frame_offsets for key in view_keys},
                video_backend=video_backend,
                t5_load_from=t5_load_from,
                t5_cfg=dict(t5_cfg),
                t5_cache_size=t5_cache_size,
            )
        ]
        self.native_dataset = load_dataset(data_or_config)
        transform = WALeRobotTransformsPretrain(
            is_train=True,
            dst_size=tuple(dst_size),
            num_frames=num_frames,
            fps=fps,
            norm_path=[{"path": norm_stats_path, "data_paths": data_paths}],
            robotype_to_embodiment_id=robotype_to_embodiment_id,
            robotype_default_embodiment_id=robotype_default_embodiment_id,
            model_action_dim=model_action_dim,
            delta_mask_by_embodiment_id=delta_mask_by_embodiment_id,
            norm_use_quantiles=norm_use_quantiles,
            norm_enable_clamp=norm_enable_clamp,
            image_cfg=image_cfg,
            num_views=len(view_keys),
            view_keys=view_keys,
            max_prompt_len=max_prompt_len,
            subtask_prob=subtask_prob,
        )
        self.native_dataset.set_transform(transform)
        self.collator = DefaultCollator(is_equal=False)

    def __len__(self) -> int:
        return len(self.native_dataset)

    def __getitem__(self, index: int) -> Any:
        return self.native_dataset[index]

    def collate(self, samples: list[Any]) -> dict[str, Any]:
        return {"data": self.collator(samples)}


class GigaWorldPolicyCollator:
    """Bind the native DefaultCollator after Trainer builds the dataset."""

    def bind(self, dataset: GigaWorldPolicyDataset) -> Any:
        if not isinstance(dataset, GigaWorldPolicyDataset):
            raise TypeError("GigaWorldPolicyCollator requires GigaWorldPolicyDataset")
        return dataset.collate


def build_dataloader(
    dataset: GigaWorldPolicyDataset,
    collate_fn: GigaWorldPolicyCollator,
    batch_sampler: Any = None,
    batch_size: int = 1,
    sampler_type: str = "cyclic",
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = True,
    prefetch_factor: int | None = None,
    **runtime_kwargs: Any,
) -> FixedBatchDataLoader:
    """Use the HP sampler once with the native GWP preprocessing pipeline."""
    del runtime_kwargs
    loader_options = {"num_workers": num_workers, "pin_memory": pin_memory,
                      "prefetch_factor": prefetch_factor}
    loader_options.update(dataset.loader_options)
    return FixedBatchDataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn.bind(dataset),
        batch_size=batch_size,
        sampler_type=sampler_type,
        seed=seed,
        drop_last=drop_last,
        **loader_options,
    )


class GigaWorldPolicyBatch(DiTBatch):
    """Declare the offline robot-data source to the generic Trainer configuration."""

    def __init__(self, mesh_context: Any, device: Any, source_type: str = "offline",
                 pp_shared_data: bool = False) -> None:
        if source_type != "offline":
            raise ValueError("GigaWorld-Policy LeRobot data is an offline mapping source")
        super().__init__(mesh_context, device, pp_shared_data)
