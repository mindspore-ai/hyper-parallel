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
"""List shipped scripts, callable locations and CLI options without importing analysis modules."""

import argparse
import ast
import json
from pathlib import Path


def catalog(folder=None, public_only=False):
    """Describe available feature scripts and their inputs."""
    folder = Path(folder) if folder else Path(__file__).resolve().parent
    entries = []

    def _describe_script():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        doc = ast.get_docstring(tree) or ""
        functions = [
            {"name": n.name, "line": n.lineno}
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        main = any(isinstance(n, ast.If) and "__name__" in ast.unparse(n.test) for n in tree.body)
        options = sorted(
            {
                arg.value
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
                for arg in node.args
                if isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and arg.value.startswith("--")
            }
        )
        return doc, functions, main, options

    for path in sorted(folder.iterdir()):
        if path.suffix == ".py":
            doc, functions, main, options = _describe_script()
            if public_only and not main:
                continue
            entries.append(
                {
                    "file": path.name,
                    "type": "python",
                    "summary": doc.split("\n")[0],
                    "cli": main,
                    "options": options,
                    "callables": functions,
                }
            )
        elif not public_only and (path.suffix in (".html", ".js") or path.name == "requirements.txt"):
            entries.append(
                {
                    "file": path.name,
                    "type": "template"
                    if path.suffix == ".html"
                    else "javascript"
                    if path.suffix == ".js"
                    else "dependencies",
                }
            )
    return {"schema_version": 1, "feature_directory": str(folder.parent), "scripts": entries}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public-only", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    text = json.dumps(catalog(public_only=a.public_only), ensure_ascii=False, indent=2) + "\n"
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
