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
"""Replay one archived DSV4.1 case using a separate checkout and fresh output directory."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml


HERE = Path(__file__).resolve().parent
MATERIALS = HERE.parent / "验证材料"


def _resolve(value, assets, output):
    if isinstance(value, dict):
        return {k: _resolve(v, assets, output) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, assets, output) for v in value]
    if isinstance(value, str):
        return value.replace("@ASSETS@", str(assets)).replace("@OUTPUT@", str(output))
    return value


def _check_assets(cfg):
    data = cfg["dataset"]
    model = cfg["model"]
    paths = [data["model_assets"]["tokenizer"]["pretrained_model_name_or_path"]]
    paths.extend(model[k] for k in ("config_path", "engram_assets_path") if model.get(k))
    prefix = data["data_path"]
    if prefix.endswith("wikitext_text_document"):
        paths.extend([prefix + ".bin", prefix + ".idx"])
    else:
        paths.append(prefix)
    missing = [name for name in paths if not Path(name).exists()]
    if missing:
        raise SystemExit("Missing input assets\n" + "\n".join(missing))


def _launch(args, case, mode, folder):
    cpu = case["device"] == "CPU"
    source = MATERIALS / "直读" / args.case / mode / "config.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config = _resolve(config, args.assets, folder / mode)
    target = folder / f"{mode}.yaml"
    driver = HERE / case["driver"]
    if not driver.is_file() or not config or "@ASSETS@" in str(config) or "@OUTPUT@" in str(config):
        raise SystemExit(f"Invalid replay material for {args.case}/{mode}")
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join([str(args.repo), env.get("PYTHONPATH", "")]), PYTHONDONTWRITEBYTECODE="1"
    )
    command = [sys.executable]
    if not cpu:
        if not args.dry_run:
            _check_assets(config)
        env.update(
            CANDIDATE=str(args.repo),
            DSV_RECIPE=case["recipe"],
            DSV_TRACE_MARKS=str(int(case.get("trace_marks", False))),
            INJECT_SCHEMA=case["runs"][mode].get("inject_schema", "0"),
            ASCEND_PROCESS_LOG_PATH=str(folder / mode / "ascend"),
        )
        env.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
        command.extend(["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={case['ranks']}"])
    command.extend([str(driver), str(target)])
    if not cpu and driver.name != "packed.py":
        command.extend([str(folder), mode])
    print(args.case, mode, "→", folder / f"{mode}.log", flush=True)
    if args.dry_run:
        print(" ".join(command))
        return 0
    (folder / mode).mkdir()
    target.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    with (folder / f"{mode}.log").open("w", encoding="utf-8") as stream:
        proc = subprocess.run(
            command, cwd=args.repo, stdout=stream, stderr=subprocess.STDOUT, env=env, check=False
        )
    print(mode, "exit", proc.returncode, flush=True)
    return proc.returncode


def main():
    """Select an archived Graph run and replay its Eager reference first."""
    index = json.loads((MATERIALS / "failure-inventory.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=list(index))
    parser.add_argument(
        "--run", help="Graph variant or CPU experiment. Eager runs automatically for NPU cases."
    )
    parser.add_argument(
        "--repo", type=Path, default=Path.cwd(), help="HyperParallel source tree matching the case"
    )
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--output", type=Path, help="Parent of a new, unique output directory")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the plan without loading model code or claiming devices",
    )
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    args.assets = args.assets.resolve()
    case = index[args.case]
    variants = list(case["runs"])
    chosen = args.run or next((name for name in variants if name != "eager"), variants[0])
    if chosen not in variants:
        parser.error("Available runs: " + ", ".join(variants))
    modes = [chosen] if case["device"] == "CPU" or chosen == "eager" else ["eager", chosen]
    print(case["version"], flush=True)
    if args.dry_run:
        folder = Path("<new-output>")
    else:
        if not (args.repo / "hyper_parallel").is_dir():
            parser.error("--repo must point to a HyperParallel source tree")
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix=f"dsv41-{args.case}-", dir=args.output)).resolve()
    codes = [_launch(args, case, mode, folder) for mode in modes]
    return int(any(codes))


if __name__ == "__main__":
    sys.exit(main())
