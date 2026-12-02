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
"""Prepare the local DeepSeek V4.1 graph recipe and start the NPU workers."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import ipaddress
import json
import math
import os
from pathlib import Path
import shutil
import sys

import pyarrow.parquet as pq
import torch
import yaml

from hyper_parallel.models.deepseek_v41.tools.prepare_deepseek_v41_assets import prepare_deepseek_v41_assets


EXAMPLE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = EXAMPLE_DIR / "assets"
RANKS_PER_NODE = 8
ENGRAM_DIVISOR = 8
PROFILE_STEP = 20
RELEASED_LAYERS = 40
CHECKPOINT_SMOKE_STEPS = 5


def _parse_args(num_nodes: int) -> argparse.Namespace:
    """Read the launcher options and validate overrides before preparing assets."""
    if num_nodes == 2:
        parser = argparse.ArgumentParser(
            prog="bash run_dsv41_2node.sh",
            description="Run the DeepSeek V4.1 graph training demo on two eight-NPU Ascend nodes.",
        )
        parser.add_argument("--master-addr", required=True, type=ipaddress.ip_address,
                            help="reachable IP address of node 0 (the same on both nodes)")
        parser.add_argument("--node-rank", required=True, type=int, choices=(0, 1),
                            help="rank of the current node")
        parser.add_argument("--master-port", type=int, default=29500,
                            help="rendezvous TCP port on node 0 (default: 29500)")
    else:
        parser = argparse.ArgumentParser(
            prog="bash run_dsv41.sh",
            description="Run the DeepSeek V4.1 graph training demo on eight Ascend NPUs.",
        )
    parser.add_argument("--optimizer", choices=("muon", "adam", "adamw"), default="muon",
                        help="optimizer (default: muon); adam is an alias for AdamW")
    parser.add_argument("--steps", type=int, help="maximum optimizer steps (default: 30)")
    parser.add_argument("--lr", type=float, help="learning rate for all parameter groups (default: 0.0001)")
    parser.add_argument("--dataset", type=Path,
                        help="local training JSONL with a text field (default: bundled WikiText)")
    parser.add_argument("--profile", action="store_true",
                        help=f"record optimizer step {PROFILE_STEP} on Ascend at Level1 (default: off)")
    parser.add_argument("--output-dir", "--output_dir", type=Path,
                        help="root for per-run logs and profiles (default: output/dsv41_graph in the checkout)")
    parser.add_argument("--eager", action="store_true", help="run in eager mode (default: GraphCompiler)")
    parser.add_argument("--num-layers", "--num_layers", type=int, choices=range(1, RELEASED_LAYERS + 1),
                        metavar=f"1..{RELEASED_LAYERS}", default=RELEASED_LAYERS,
                        help=f"number of decoder layers (default: {RELEASED_LAYERS})")
    checkpoint_mode = parser.add_mutually_exclusive_group()
    checkpoint_mode.add_argument("--save-ckpt", "--save_ckpt", action="store_true",
                                 help="save step 0 model weights to ./saved_ckpt, then run five eager steps")
    checkpoint_mode.add_argument("--load-ckpt", "--load_ckpt", action="store_true",
                                 help="start from the step 0 model weights in ./saved_ckpt")
    args = parser.parse_args()
    if args.save_ckpt:
        if args.steps not in (None, CHECKPOINT_SMOKE_STEPS):
            parser.error(f"--save_ckpt requires --steps={CHECKPOINT_SMOKE_STEPS} when --steps is supplied")
        if args.profile:
            parser.error("--save_ckpt runs five steps and cannot be combined with --profile")
        args.steps = CHECKPOINT_SMOKE_STEPS
        args.eager = True
    if num_nodes == 2:
        if args.master_addr.is_unspecified:
            parser.error("--master-addr must be a reachable IP address of node 0")
        if not 1 <= args.master_port <= 65535:
            parser.error("--master-port must be between 1 and 65535")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.profile and args.steps is not None and args.steps < PROFILE_STEP:
        parser.error(f"--profile requires at least {PROFILE_STEP} steps")
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be finite and positive")
    caller_dir = Path(os.environ.get("DSV41_CALLER_DIR", "."))
    if args.save_ckpt or args.load_ckpt:
        args.checkpoint_root = (caller_dir / "saved_ckpt").resolve()
    if args.output_dir is not None:
        args.output_dir = (caller_dir / args.output_dir.expanduser()).resolve()
    if args.dataset is not None:
        args.dataset = (caller_dir / args.dataset.expanduser()).resolve()
        if args.dataset.suffix != ".jsonl" or not args.dataset.is_file() or args.dataset.stat().st_size == 0:
            parser.error(f"--dataset must be a nonempty JSONL file: {args.dataset}")
    return args


def _check_devices() -> None:
    """Check CANN and NPU visibility before spawning workers."""
    try:
        # The optional extension registers torch.npu. CLI help also works without it.
        import torch_npu  # pylint: disable=import-outside-toplevel
    except (ImportError, OSError) as error:
        raise SystemExit(f"Cannot load torch_npu in the current environment: {error}") from error
    count = torch.npu.device_count()
    if count != RANKS_PER_NODE:
        raise SystemExit(
            f"Expected {RANKS_PER_NODE} visible NPUs per node but found {count} (torch_npu {torch_npu.__version__}). "
            "Set ASCEND_RT_VISIBLE_DEVICES to eight available devices."
        )


def _configure_initial_checkpoint(args: argparse.Namespace, config: dict, model_dir: Path, engram: Path) -> None:
    """Record the recipe identity or configure a strict weights-only restore."""
    if not (args.save_ckpt or args.load_ckpt):
        return
    model = {key: value for key, value in config["model"].items() if key not in ("config_path", "engram_assets_path")}
    identity = {
        "model": model,
        "model_init_dtype": config["model_init_dtype"],
        "assets": {path.name: sha256(path.read_bytes()).hexdigest()
                   for path in (model_dir / "config.json", engram)},
    }
    if args.save_ckpt:
        metadata = {"seed": config["training"]["seed"], "identity": identity}
        (model_dir.parent / "step_0_recipe.json").write_text(json.dumps(metadata), encoding="utf-8")
        return

    checkpoint = args.initial_checkpoint
    metadata = json.loads((checkpoint / "recipe.json").read_text(encoding="utf-8"))
    if metadata["identity"] != identity:
        raise SystemExit(
            f"Incompatible model configuration for {checkpoint}. Match the saved model depth, dtype, and assets."
        )
    config["training"]["seed"] = metadata["seed"]
    config["checkpoint"].update(
        restore_from=str(checkpoint), restore_optimizer=False,
        restore_train_state=False, restore_dataloader_state=False,
    )


def _prepare_recipe(args: argparse.Namespace, run_dir: Path, num_nodes: int) -> Path:
    """Resolve the base Muon recipe and materialize its local input assets."""
    release_dir = ASSETS_DIR / "deepseek-v41-flash"
    engram_assets = run_dir / "engram.json"
    prepare_deepseek_v41_assets(
        release_dir, engram_assets, bucket_base=64, parameter_divisor=ENGRAM_DIVISOR, table_pad_multiple=2,
    )

    model_dir = run_dir / "model"
    model_dir.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(release_dir / name, model_dir / name)
    model_config = json.loads((release_dir / "config.json").read_text(encoding="utf-8"))
    model_config["text_config"]["engram_head_dim"] //= ENGRAM_DIVISOR
    (model_dir / "config.json").write_text(json.dumps(model_config, indent=2) + "\n", encoding="utf-8")

    dataset_path = args.dataset
    if dataset_path is None:
        dataset_path = run_dir / "wikitext-train.jsonl"
        parquet_file = pq.ParquetFile(ASSETS_DIR / "wikitext-2-raw-train.parquet")
        with dataset_path.open("w", encoding="utf-8") as output:
            for batch in parquet_file.iter_batches(columns=["text"]):
                for row in batch.to_pylist():
                    if row["text"].strip():
                        output.write(json.dumps(row, ensure_ascii=False) + "\n")

    config = yaml.safe_load((EXAMPLE_DIR / "train_demo_graph_muon.yaml").read_text(encoding="utf-8"))
    config["model"].update(config_path=str(model_dir), engram_assets_path=str(engram_assets),
                           num_hidden_layers=args.num_layers)
    active_ratios = model_config["text_config"]["compress_ratios"][:args.num_layers]
    config["dataloader"]["get_batch"]["runtime_input_adapter"]["compress_ratios"] = sorted(set(active_ratios) - {0})
    if args.eager:
        config["compile"].update(enabled=False, use_joint_graph=False)
    dataset = config["dataset"]
    dataset["model_assets"]["tokenizer"]["pretrained_model_name_or_path"] = str(model_dir)
    dataset["data_path"] = str(dataset_path)
    dataset["data_config"]["cache_dir"] = str(run_dir / "data-cache")
    config["checkpoint"]["checkpoint_dir"] = str(run_dir / "checkpoint")
    if num_nodes == 2:
        # Scale the data-parallel shard groups while keeping the per-rank batch and TP/EP degrees.
        config["fsdp_config"]["dp_shard_size"] *= num_nodes
        config["fsdp_config"]["edp_shard_size"] *= num_nodes
        config["training"]["global_batch_size"] *= num_nodes
        dataset["data_config"]["no_shared_storage"] = True
    if args.steps is not None:
        config["training"]["max_steps"] = args.steps

    if args.profile:
        config["profiler"].update(
            enable=True, start_step=PROFILE_STEP, stop_step=PROFILE_STEP,
            level=1, output_path=str(run_dir),
        )

    optimizer = config["optimizer"]
    if args.optimizer != "muon":
        optimizer["_target_"] = "hyper_parallel.components.optim.builders.AdamW"
        del optimizer["muon_config"]
    if args.lr is not None:
        optimizer["adamw_config"]["adamw_lr"] = args.lr
        if "muon_config" in optimizer:
            optimizer["muon_config"]["muon_lr"] = args.lr
        config["lr_scheduler"]["lr_config"]["lr"] = args.lr

    _configure_initial_checkpoint(args, config, model_dir, engram_assets)
    recipe = run_dir / "train.yaml"
    recipe.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return recipe


def main() -> None:
    """Launch the checkout's text trainer with a local or two-node rendezvous."""
    num_nodes = 2 if os.environ.get("DSV41_NUM_NODES") == "2" else 1
    args = _parse_args(num_nodes)
    if args.load_ckpt:
        args.initial_checkpoint = (args.checkpoint_root / "step_0").resolve()
        if not (args.initial_checkpoint / "recipe.json").is_file():
            raise SystemExit(f"No complete step 0 checkpoint under {args.checkpoint_root}. Run with --save_ckpt first.")
    _check_devices()
    output_dir = args.output_dir or Path("output/dsv41_graph").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    node_suffix = f".node{args.node_rank}" if num_nodes == 2 else ""
    run_dir = output_dir / f"run_dsv41.{timestamp}{node_suffix}"
    run_dir.mkdir()
    optimizer = "Muon" if args.optimizer == "muon" else "AdamW"
    rendezvous = ["--standalone"]
    node_description = "one node"
    if num_nodes == 2:
        rendezvous = [
            "--rdzv-backend=static", "--nnodes=2", f"--node-rank={args.node_rank}",
            f"--master-addr={args.master_addr}", f"--master-port={args.master_port}",
        ]
        node_description = f"node {args.node_rank} of 2, rendezvous {args.master_addr} port {args.master_port}"
    execution_mode = "eager" if args.eager else "GraphCompiler"
    print(f"Preparing DeepSeek V4.1 {execution_mode} training with {optimizer} on {node_description}.", flush=True)
    print(f"Run directory: {run_dir}", flush=True)
    recipe = _prepare_recipe(args, run_dir, num_nodes)
    log_options = ["--redirects", "3", "--tee", "0"] if num_nodes == 2 and args.node_rank == 1 else ["--tee", "3"]
    checkpoint_options = ["--save-path", str(args.checkpoint_root)] if args.save_ckpt else []
    os.execv(sys.executable, [
        sys.executable, "-m", "torch.distributed.run", *rendezvous,
        f"--nproc-per-node={RANKS_PER_NODE}", "--log-dir", str(run_dir / "logs"), *log_options,
        "--module", "hyper_parallel.compile.examples.dsv41_graph.train_dsv41", str(recipe), *checkpoint_options,
    ])


if __name__ == "__main__":
    main()
