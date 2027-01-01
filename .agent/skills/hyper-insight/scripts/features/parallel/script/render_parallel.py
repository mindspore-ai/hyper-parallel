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
"""Render the final report, caching its compressed payload separately from the UI template."""

import time
from importlib import import_module
import argparse
import json
import os
from pathlib import Path
from workflow_support import load_json, write_json, file_state, code_key, digest, update_section
from workflow_support import shared_report, feature_enabled


def chat_bundle():
    """Assemble the scripts for the report conversation panel."""
    script = Path(__file__).resolve().parent
    library = (script / "markdown-it.min.js").read_text(encoding="utf-8").replace("</script", "<\\/script")
    license_text = (script / "markdown-it.LICENSE").read_text(encoding="utf-8")
    chat = (script / "analysis_chat.js").read_text(encoding="utf-8")
    markdown = (
        "const markdownEngine=(()=>{const module={exports:{}},exports=module.exports;\n"
        + library
        + "\nreturn module.exports;})();"
    )
    return "\n".join([chat, "/*! " + license_text + " */", markdown])


def timeline_section(encoded, summary, details, layers):
    """Render the interactive timeline with its embedded data."""
    script = Path(__file__).resolve().parent
    section = (script / "parallel_timeline.html").read_text(encoding="utf-8")
    section = section.replace("__FAST_TIMELINE__", json.dumps(feature_enabled("TIMELINE")))
    for name, filename in (
        ("__COLUMN_UI__", "compact_timeline.js"),
        ("__DETAIL_UI__", "detail_panels.js"),
        ("__INTERACTION_UI__", "timeline_interactions.js"),
    ):
        section = section.replace(name, (script / filename).read_text(encoding="utf-8"))
    modules = ["balance_rules.js", "timeline_assistant.js"]
    study = ""
    if os.getenv("HYPERINSIGHT_CASES", "1") != "0":
        modules.extend(["case_diagrams.js", "case_search.js"])
        study = (script / "case_study.html").read_text(encoding="utf-8")
        windows = (script / "case_windows.json").read_text(encoding="utf-8").replace("<", "\\u003c")
        study = study.replace("__CASE_WINDOWS__", windows)
    section = section.replace("__CASE_STUDY__", study)
    assistant = "\n".join((script / name).read_text(encoding="utf-8") for name in modules)
    section = section.replace("__ASSISTANT_UI__", assistant)
    section = section.replace("__ASSISTANT_CHAT__", chat_bundle())
    layer_data = json.dumps(layers, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    marker_data = (script / "mindstudio_timeline.json").read_text(encoding="utf-8").replace("<", "\\u003c")
    return (
        section.replace("__DATA__", encoded)
        .replace("__SUMMARY__", summary)
        .replace("__DETAILS__", details)
        .replace("__LAYER_DATA__", layer_data)
        .replace("__MINDSTUDIO_MARKERS__", marker_data)
    )


def rendered_layers(output, source, script):
    """Rendered layers."""
    collect_layer_regions = import_module("layer_markers").collect_layer_regions

    cached = output / "layer_markers.json"
    key = digest({"source": file_state(source), "code": code_key(script, ["layer_markers.py"])})
    previous = load_json(cached) if cached.exists() else {}
    if previous.get("key") == key:
        return previous["regions"]
    report = shared_report(source) or load_json(source)
    regions = collect_layer_regions(report)
    # An archived report can still render without its raw trace. Retry attribution if it reappears.
    if regions or not any(
        str(region.get("source_name", "")).startswith("hy106.phase.")
        for region in report.get("compute_regions", [])
    ):
        write_json(cached, {"key": key, "regions": regions})
    return regions


def payload_from_html(path):
    text = Path(path).read_text(encoding="utf-8")
    marker = '<script type="application/json" id="pp-schedule-data">'
    start = text.index(marker) + len(marker)
    return text[start : text.index("</script>", start)]


def render(output_dir, html, payload_html=None):
    """Render the feature from its saved analysis data."""
    timings = import_module("timeline_payload").timings

    timings.clear()
    out = Path(output_dir)
    source = out / "unified_report.json"
    script = Path(__file__).resolve().parent
    refresh = import_module("refresh_domains").refresh

    refresh(out)
    parallel_domain_split_module = import_module("parallel_domain_split")
    start = parallel_domain_split_module.START
    end = parallel_domain_split_module.END
    presentation_summary_module = import_module("presentation_summary")
    collect_summary = presentation_summary_module.collect_summary
    encode_summary = presentation_summary_module.encode_summary

    pp = load_json(out / "report.json")
    manifest = (
        load_json(out / "analysis_manifest.json") if (out / "analysis_manifest.json").exists() else {}
    )
    presentation = collect_summary(pp, manifest.get("input", {}).get("log_dir"))
    write_json(out / "presentation_summary.json", presentation)
    collect_details = import_module("operator_details").collect_details

    initial_details, details_stats = collect_details(out)
    # The detail sidecar has its own source/code cache; validate once per version.
    check_key = digest(
        {
            "details": file_state(out / "operator_details.json"),
            "validator": code_key(script, ["validate_operator_details.py", "operator_details.py"]),
        }
    )

    def _load_metadata():
        nonlocal pp
        check_meta = out / "operator_details_validation.meta.json"
        check_file = out / "operator_details_validation.json"
        verified = (
            check_meta.exists()
            and check_file.exists()
            and load_json(check_meta).get("key") == check_key
            and load_json(check_meta).get("result_state") == file_state(check_file)
        )
        if not verified:
            validate_details = import_module("validate_operator_details").validate

            checked = validate_details(out)
            if not checked["passed"]:
                raise ValueError("算子详情来源核对失败：" + str(checked["errors"][:5]))
            write_json(check_meta, {"key": check_key, "result_state": file_state(check_file)})
        details_stats["validation_passed"] = True
        detail_data = load_json(out / "operator_details.json")
        key = digest(
            {
                "report": file_state(source),
                "details": file_state(out / "operator_details.json"),
                "encoder": code_key(script, ["timeline_payload.py", "compact_timeline.py"]),
            }
        )
        cached = out / "html_payload.json"
        meta_path = out / "html_payload.meta.json"
        hit = False
        if cached.exists() and meta_path.exists():
            meta = load_json(meta_path)
            hit = meta.get("source_key") == key and meta.get("payload_state") == file_state(cached)
        if hit:
            encoded = cached.read_text(encoding="utf-8")
        else:
            timeline_payload_module = import_module("timeline_payload")
            encode_report = timeline_payload_module.encode_report
            unpack = timeline_payload_module.unpack
            decode_report = timeline_payload_module.decode_report

            if payload_html:
                encoded = payload_from_html(payload_html)
                envelope = json.loads(encoded)
                data = (
                    unpack(envelope["metadata"])
                    if envelope.get("encoding") in ("gzip-base64-chunks", "gzip-base64-columns-v1")
                    else decode_report(envelope)
                )
                pp = load_json(out / "report.json")
                summary = load_json(out / "unified_summary.json")
                if (
                    data.get("profiling_path") != pp.get("profiling_path")
                    or data.get("stats", {}).get("event_count") != summary["stats"]["event_count"]
                    or data.get("time_origin_us") != pp["time_origin_us"]
                ):
                    raise ValueError("指定HTML载荷与当前报告不属于同一输入/结果。")
            else:
                encoded = encode_report(
                    shared_report(source) or load_json(source), detail_data.get("compute_event_refs", {})
                )
            temporary = cached.with_suffix(".tmp")
            temporary.write_text(encoded, encoding="utf-8")
            temporary.replace(cached)
            envelope = json.loads(encoded)
            write_json(
                meta_path,
                {
                    "source_key": key,
                    "payload_state": file_state(cached),
                    "encoding": envelope.get("encoding"),
                },
            )
        encode_details = import_module("operator_details").encode_details

        envelope = json.loads(encoded)
        details = initial_details
        if envelope.get("detail_refs_embedded", False) or not feature_enabled("PIPELINE"):
            details = encode_details(detail_data, embedded_refs=envelope.get("detail_refs_embedded", False))
        section = timeline_section(
            encoded, encode_summary(presentation), details, rendered_layers(out, source, script)
        )
        dock = (script / "analysis_dock.html").read_text(encoding="utf-8")
        started = time.perf_counter()
        update_section(
            html,
            start,
            end,
            "<!-- MSINSIGHT:assistant:START -->" + dock + "<!-- MSINSIGHT:assistant:END -->" + section,
        )
        if feature_enabled("PIPELINE"):
            write_json(out / "encoding.meta.json", dict(timings, write=time.perf_counter() - started))
        return {
            "html": str(Path(html).resolve()),
            "payload_cache_hit": hit,
            "payload": str(cached),
            "operator_details": details_stats,
        }

    return _load_metadata()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--html", type=Path, required=True)
    p.add_argument("--payload-from-html", type=Path)
    a = p.parse_args()
    print(render(a.output_dir, a.html, a.payload_from_html))
