# Copyright 2026 HyperInsight contributors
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
"""Render the existing report without rescanning profiling data."""

from importlib import import_module
import argparse
import json
from pathlib import Path
from workflow_support import load_json, update_section


def render(output_dir, html):
    """Render."""
    cluster_step_time_module = import_module("cluster_step_time")
    start = cluster_step_time_module.START
    end = cluster_step_time_module.END
    section_path = cluster_step_time_module.SECTION_PATH

    data = load_json(Path(output_dir) / "report.json")
    # Keep existing reports and CSV presentation in sync without reclassifying events.
    global_overview_module = import_module("global_overview")
    columns = global_overview_module.columns
    overview_csv = global_overview_module.overview_csv
    write_json = import_module("workflow_support").write_json

    if data.get("overview") and data["overview"].get("columns") != columns():
        data["overview"]["columns"] = columns()
        write_json(Path(output_dir) / "report.json", data)
        for step in data["steps"]:
            for mode in ("time", "percent"):
                (Path(output_dir) / f"overview_step_{step}_{mode}.csv").write_text(
                    overview_csv(data, step, mode), encoding="utf-8-sig", newline=""
                )
    encoded = (
        json.dumps(data, ensure_ascii=False, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    update_section(html, start, end, section_path.read_text(encoding="utf-8").replace("__DATA__", encoded))
    return str(Path(html).resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--html", type=Path, required=True)
    a = p.parse_args()
    print(render(a.output_dir, a.html))
