"""OpenLoop visualization utilities for VGA training."""

import logging
import os

import numpy as np
import matplotlib.pyplot as plt
import cv2

from wall_wm.utils.io import save_video
from wall_wm.model.core.action.normalizer import resolve_normalizer_dataset_names

import torch

logger = logging.getLogger(__name__)


def get_data_configs(config):
    default_data_config = {
        "train_test_split": 0.95,
        "split_seed": 42,
        "batch_size": 8,
        "action_horizon": 21,
        "action_history_length": 0,
        "image_horizon": 1,
        "image_history_length": 1,
        "image_history_interval": 1,
        "left_padding": False,
        "right_padding": False,
        "return_first_obs": False,
        "return_last_obs": False,
        "randomize_obs_after": None,
        "datasets": [],
        "labeled_pathes": [],
        # Required for generating next_obs
        "future_image_length": 20,
        "future_image_interval": 2,
        # Required for generating instruction fields
        "instruction_key": ["instruction", "subtask_generation", "distribute"],
    }
    # None means unset (dump_config emits explicit nulls); don't clobber defaults.
    data_config = default_data_config | {
        k: v for k, v in config.items() if v is not None
    }
    return data_config


def _uwm_process_batch(batch, normalizer_action=None, normalizer_propri=None):
    """Applies normalization to the action and agent_pos fields of a batch."""
    if normalizer_action is not None and "action" in batch:
        action_tensor = batch["action"]
        batch_size = action_tensor.shape[0]
        dataset_names = resolve_normalizer_dataset_names(
            batch.get("dataset_name"),
            normalizer_action,
            batch_size,
            source="openloop batch dataset_name",
        )
        normalized_action = normalizer_action.normalize_data(
            action_tensor, dataset_names
        )
        batch["action"] = normalized_action

    if normalizer_propri is not None and "obs" in batch and "agent_pos" in batch["obs"]:
        agent_pos_tensor = batch["obs"]["agent_pos"]
        batch_size = agent_pos_tensor.shape[0]
        dataset_names = resolve_normalizer_dataset_names(
            batch.get("dataset_name"),
            normalizer_propri,
            batch_size,
            source="openloop batch dataset_name",
        )
        normalized_agent_pos = normalizer_propri.normalize_data(
            agent_pos_tensor, dataset_names
        )
        batch["obs"]["agent_pos"] = normalized_agent_pos

    return batch


class OpenLoopDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        model_config,
        processor=None,
        action_tokenizer=None,
        normalizer_action=None,
        normalizer_propri=None,
        episodes_path=None,
        episode_index=0,
    ):
        # Closed-source X2RDataConfig + VGDataProcessor are reached through
        # the active data backend so this file stays free of internal_dataset_backend names.
        from wall_wm.data import data_backend

        backend = data_backend()

        # Accept either an already-built X2RDataConfig (new Path C) or a
        # legacy yaml-shaped dict (``{"data": {...}, "dof_config": {...}}``).
        # We detect "already-built" by duck-typing on agent_pos_config.
        if hasattr(model_config, "agent_pos_config") and hasattr(
            model_config, "dof_config"
        ):
            data_config = model_config
        else:
            # Pass the full yaml dict (not only "data") so the backend can
            # resolve fields like fixed_resolution / height / width from
            # vga_args / top-level keys.
            dataload_config = get_data_configs(model_config["data"])
            data_config = backend.load_trainer_data_config_from_yaml_dict(
                {**model_config, "data": dataload_config}
            )
        obs_action_keys = list(data_config.agent_pos_config.keys())
        predict_action_keys = list(data_config.dof_config.keys())
        logger.info(
            "obs_action_keys: %s, predict_action_keys: %s",
            obs_action_keys,
            predict_action_keys,
        )
        processor = backend.make_vg_processor(
            data_config,
            normalizer_action=normalizer_action,
            normalizer_propri=normalizer_propri,
        )

        topic_item = {"path": episodes_path, "type": "x2_normal"}
        episodes_list = processor.check_episode(topic_item)
        episode = episodes_list[episode_index]

        frame_generator = processor.get_frame(episode, is_train=False)

        self.frames = []
        chunk_count = 0
        for frames_chunk in frame_generator:
            logger.info(
                "  Chunk %s: %s frames, first frame index: %s",
                chunk_count,
                len(frames_chunk),
                frames_chunk[0]["frame"] if frames_chunk else "empty",
            )
            self.frames.extend(frames_chunk)
            chunk_count += 1

        logger.info(
            "OpenLoopDataset: %s frames loaded from %s for episode index %s",
            len(self.frames),
            episodes_path,
            episode_index,
        )

        self.processor = processor
        self.action_tokenizer = action_tokenizer
        self.normalizer_action = normalizer_action
        self.normalizer_propri = normalizer_propri
        self.episode = episode
        self.data_config = data_config

    def __len__(self):
        return len(self.frames)

    def get_chunks_generator(self):
        """Return chunk generator in time order."""
        return self.processor.get_frame(self.episode, is_train=False)

    def get_all_chunks(self):
        """Return all chunks in time order."""
        chunks = []
        for frames_chunk in self.get_chunks_generator():
            chunks.append(frames_chunk)
        return chunks

    def get_custom_segments(self, segment_size):
        """Get frames by custom segment size."""
        segments = []
        for i in range(0, len(self.frames), segment_size):
            segment = self.frames[i : i + segment_size]
            segments.append(segment)
        return segments

    def __getitem__(self, idx):
        batch = [self.frames[idx]]
        batched = self.processor._collate_nested_dicts(batch)
        # VGDataProcessor._uwm_process_batch only takes batch as argument,
        # normalizers are set in processor's __init__
        batched = self.processor._uwm_process_batch(batched)
        return batched


def ensure_video_format(video_array):
    """Ensure video array format is correct for W&B logging."""
    if video_array is None:
        return None

    if not isinstance(video_array, np.ndarray):
        video_array = np.array(video_array)

    if video_array.dtype != np.uint8:
        if video_array.max() <= 1.0:
            video_array = (video_array * 255).astype(np.uint8)
        else:
            video_array = video_array.astype(np.uint8)

    video_array = np.clip(video_array, 0, 255)

    if len(video_array.shape) == 3:
        video_array = np.stack([video_array] * 3, axis=-1)
    elif len(video_array.shape) == 4 and video_array.shape[-1] == 1:
        video_array = np.concatenate([video_array] * 3, axis=-1)

    return video_array


def save_comparison_video(
    generated_video,
    gt_video,
    prompt,
    config,
    sample_index,
    output_dir="./inference_outputs/openloop_videos",
    interval=None,
):
    """Save comparison video (GT vs Generated)."""
    if isinstance(generated_video, list):
        gen_video_np = np.array([np.array(frame) for frame in generated_video])
    else:
        gen_video_np = (
            generated_video.cpu().numpy()
            if isinstance(generated_video, torch.Tensor)
            else np.array(generated_video)
        )

    gen_video_np = ensure_video_format(gen_video_np)
    logger.info(
        "Generated video shape: %s, dtype: %s",
        gen_video_np.shape,
        gen_video_np.dtype,
    )

    gt_video_np = None
    if gt_video is not None:
        if isinstance(gt_video, list):
            gt_video_np = np.array([np.array(frame) for frame in gt_video])
        elif isinstance(gt_video, torch.Tensor):
            gt_video_np = gt_video.cpu().numpy()

        gt_video_np = ensure_video_format(gt_video_np)
        logger.info(
            "GT video shape: %s, dtype: %s",
            gt_video_np.shape,
            gt_video_np.dtype,
        )
    else:
        logger.info("No GT video data")

    if gt_video_np is not None:
        comparison_frames = []
        for frame_idx in range(len(gen_video_np)):
            gt_frame = cv2.resize(
                gt_video_np[frame_idx],
                (config["validation"]["width"], config["validation"]["height"]),
            )
            gen_frame = cv2.resize(
                gen_video_np[frame_idx],
                (config["validation"]["width"], config["validation"]["height"]),
            )
            gt_frame = cv2.putText(
                gt_frame.copy(),
                "GT",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            gen_frame = cv2.putText(
                gen_frame.copy(),
                "Generated",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )

            short_prompt = prompt[:500] + "..." if len(prompt) > 500 else prompt
            prompt_lines = [
                short_prompt[i : i + 50] for i in range(0, len(short_prompt), 50)
            ]
            for line_idx, line in enumerate(prompt_lines):
                y_position = 60 + line_idx * 25
                gt_frame = cv2.putText(
                    gt_frame.copy(),
                    line,
                    (10, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    1,
                )

            comparison_frame = np.concatenate([gt_frame, gen_frame], axis=1)

            if frame_idx == 0:
                comparison_frames.append(comparison_frame)
            else:
                repeat_times = 4 if interval == 81 else 1
                for _ in range(repeat_times):
                    comparison_frames.append(comparison_frame)

        comparison_video = np.array(comparison_frames)
    else:
        comparison_video = gen_video_np

    os.makedirs(output_dir, exist_ok=True)
    local_path = os.path.join(output_dir, f"sample_{sample_index}.mp4")
    local_video = ensure_video_format(comparison_video)
    save_video(local_video, local_path, fps=8)

    return local_path, comparison_frames


def _resolve_cartesian_pos_indices(dof_config, action_dim_names, action_dim):
    """Locate (label, [x,y,z]) for each cartesian_pos block in the dof_config.

    Returns a list like [("Left", [0,1,2]), ("Right", [10,11,12])].
    Falls back to legacy 14-dim layout, then to "first 3 dims".
    """
    arms = []
    if dof_config is not None:
        offset = 0
        for key, dim in dof_config.items():
            if "cartesian_pos" in key and dim >= 3:
                if "left" in key.lower():
                    label = "Left"
                elif "right" in key.lower():
                    label = "Right"
                else:
                    label = key
                arms.append((label, [offset, offset + 1, offset + 2]))
            offset += dim
        if arms:
            return arms

    if action_dim == 14:
        return [("Left", [0, 1, 2]), ("Right", [7, 8, 9])]

    if action_dim_names and len(action_dim_names) >= 3:
        return [
            (
                "First 3 Dims",
                [0, 1, 2],
                [action_dim_names[0], action_dim_names[1], action_dim_names[2]],
            )
        ]
    return [("First 3 Dims", [0, 1, 2])]


def plot_action_comparison(
    all_pred_actions,
    all_gt_actions,
    all_time_indices,
    action_dim_names,
    interval,
    all_comb_frames=None,
    output_dir="./inference_outputs/openloop_eval",
    global_step=0,
    timestamp_vis=True,
    action_dim=14,
    dof_config=None,
):
    """Plot action prediction vs ground truth comparison."""
    if len(all_pred_actions) == 0:
        logger.info("No action data collected, cannot plot comparison")
        return None, None

    full_pred_actions = np.concatenate(all_pred_actions, axis=0)
    full_gt_actions = np.concatenate(all_gt_actions, axis=0)
    full_time_indices = np.concatenate(all_time_indices, axis=0)

    logger.info(
        "Plotting Action comparison: total length %s, action dim %s",
        len(full_time_indices),
        full_pred_actions.shape[1],
    )

    os.makedirs(output_dir, exist_ok=True)
    tmp_dir = os.path.join(output_dir, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    # Detailed plot: each dimension separately
    n_cols = 2 if action_dim > 7 else 1
    n_rows = int(np.ceil(action_dim / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10 * n_cols, 5 * n_rows))
    fig.suptitle("Detailed Action Analysis per Dimension (Segmented)", fontsize=16)

    if action_dim == 1:
        axes = np.array([[axes]])
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)

    for dim in range(action_dim):
        row = dim % n_rows
        col = dim // n_rows
        ax = axes[row, col]

        for i, (pred_seg, gt_seg, time_seg) in enumerate(
            zip(all_pred_actions, all_gt_actions, all_time_indices)
        ):
            ax.plot(
                time_seg,
                gt_seg[:, dim],
                "b-",
                linewidth=2,
                label="GT" if i == 0 else "",
            )
            ax.plot(
                time_seg,
                pred_seg[:, dim],
                "r--",
                linewidth=2,
                label="Pred" if i == 0 else "",
            )

        ax.set_title(f"{action_dim_names[dim]} (Dim {dim})", fontsize=12)
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Value")
        ax.legend()
        ax.grid(True, alpha=0.3)

        dim_error = np.abs(full_pred_actions[:, dim] - full_gt_actions[:, dim])
        mean_error = np.mean(dim_error)
        max_error = np.max(dim_error)
        ax.text(
            0.02,
            0.98,
            f"MAE: {mean_error:.4f}\nMax: {max_error:.4f}",
            transform=ax.transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )

    plt.tight_layout()
    detailed_plot_path = os.path.join(
        output_dir, f"action_detailed_comparison_{global_step}.png"
    )
    fig.savefig(detailed_plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Detailed Action comparison saved: %s", detailed_plot_path)

    # 3D trajectory plot — works for any dof_config layout containing
    # one or more *cartesian_pos* blocks (e.g. 14-dim absolute, 20-dim with
    # 6D rotations, single-arm setups, ...).
    if action_dim >= 3:
        arms = _resolve_cartesian_pos_indices(dof_config, action_dim_names, action_dim)
        n_arms = len(arms)

        fig = plt.figure(figsize=(8, max(5, 5 * n_arms)))
        for plot_idx, arm in enumerate(arms):
            label, idxs = arm[0], arm[1]
            axis_labels = (
                arm[2] if len(arm) > 2 else ("X (Forward)", "Y (Left)", "Z (Up)")
            )
            ax = fig.add_subplot(n_arms, 1, plot_idx + 1, projection="3d")
            for i, (pred_seg, gt_seg) in enumerate(
                zip(all_pred_actions, all_gt_actions)
            ):
                gt_xyz = gt_seg[:, idxs]
                pred_xyz = pred_seg[:, idxs]
                ax.plot(
                    gt_xyz[:, 0],
                    gt_xyz[:, 1],
                    gt_xyz[:, 2],
                    "b-",
                    linewidth=2,
                    alpha=0.8,
                    label="Ground Truth" if i == 0 else "",
                )
                ax.plot(
                    pred_xyz[:, 0],
                    pred_xyz[:, 1],
                    pred_xyz[:, 2],
                    "r--",
                    linewidth=2,
                    alpha=0.8,
                    label="Prediction" if i == 0 else "",
                )

            first_gt = all_gt_actions[0][0, idxs]
            last_gt = all_gt_actions[-1][-1, idxs]
            ax.scatter(*first_gt, c="green", s=100, marker="o", label="Start")
            ax.scatter(*last_gt, c="red", s=100, marker="x", label="End")
            ax.set_xlabel(axis_labels[0])
            ax.set_ylabel(axis_labels[1])
            ax.set_zlabel(axis_labels[2])
            ax.set_title(f"{label} 3D Trajectory")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        trajectory_3d_path = os.path.join(
            output_dir, f"action_3d_trajectory_{global_step}.png"
        )
        plt.savefig(trajectory_3d_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info("3D trajectory saved: %s", trajectory_3d_path)

    # Statistics
    overall_mae = np.mean(np.abs(full_pred_actions - full_gt_actions))
    overall_mse = np.mean((full_pred_actions - full_gt_actions) ** 2)
    logger.info("\nOverall Action prediction stats:")
    logger.info("Total length: %s time steps", len(full_time_indices))
    logger.info("Overall MAE: %.6f", overall_mae)
    logger.info("Overall MSE: %.6f", overall_mse)

    return overall_mae, overall_mse
