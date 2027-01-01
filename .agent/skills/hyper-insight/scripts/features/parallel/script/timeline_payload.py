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
"""Lossless self-contained HTML transport; canonical JSON outputs stay intact."""

from importlib import import_module
import base64
import gzip
import hashlib
import json
import time
from collections import defaultdict

timings: dict[str, float] = defaultdict(float)


def pack(value):
    """Compress a payload and record serialization timings."""
    start = time.perf_counter()
    raw = json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    encoded = time.perf_counter()
    compressed = gzip.compress(raw, compresslevel=6, mtime=0)
    packed = time.perf_counter()
    result = {
        "uncompressed_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "data": base64.b64encode(compressed).decode("ascii"),
    }
    timings["serialize"] += encoded - start
    timings["compress"] += packed - encoded
    timings["encode"] += time.perf_counter() - packed
    return result


def encode_report(report, compute_refs=None):
    """Encode report."""
    compact_timeline_module = import_module("compact_timeline")
    encode_columns = compact_timeline_module.encode_columns
    numbers = compact_timeline_module.numbers

    events = report.get("events", [])
    metadata = pack({key: value for key, value in report.items() if key != "events"})
    chunks = []
    for start in range(0, len(events), 25000):
        rows = events[start : start + 25000]
        block = {"count": len(rows), "columns": encode_columns(rows)}
        if compute_refs is not None:
            refs = [compute_refs.get(str(row["event_id"])) for row in rows]
            block["compute_refs"] = {
                "records": numbers([ref[0] if ref else -1 for ref in refs]),
                "lines": numbers([ref[1] if ref else 0 for ref in refs]),
            }
        chunks.append(pack(block))
    envelope = {
        "mode": "unified",
        "encoding": "gzip-base64-columns-v1",
        "metadata": metadata,
        "event_chunks": chunks,
        "event_count": len(events),
        "detail_refs_embedded": compute_refs is not None,
        "uncompressed_bytes": metadata["uncompressed_bytes"] + sum(c["uncompressed_bytes"] for c in chunks),
    }
    return json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))


def decode_report(encoded):
    """Restore the timeline from its compact representation."""
    envelope = json.loads(encoded) if isinstance(encoded, str) else encoded
    if envelope.get("encoding") == "gzip-base64-columns-v1":
        decode_columns = import_module("compact_timeline").decode_columns

        result = unpack(envelope["metadata"])
        result["events"] = []
        for part in envelope["event_chunks"]:
            block = unpack(part)
            result["events"].extend(decode_columns(block["columns"], block["count"]))
        if len(result["events"]) != envelope["event_count"]:
            raise ValueError("HTML列式事件数不匹配")
        return result
    if envelope.get("encoding") == "gzip-base64-chunks":
        result = unpack(envelope["metadata"])
        result["events"] = []
        for part in envelope["event_chunks"]:
            result["events"].extend(unpack(part))
        if len(result["events"]) != envelope["event_count"]:
            raise ValueError("HTML分块事件数不匹配")
        return result
    if envelope.get("encoding") != "gzip-base64":
        return envelope
    return unpack(envelope)


def unpack(part):
    raw = gzip.decompress(base64.b64decode(part["data"], validate=True))
    if len(raw) != part["uncompressed_bytes"] or hashlib.sha256(raw).hexdigest() != part["sha256"]:
        raise ValueError("HTML图表数据长度或校验和不匹配")
    return json.loads(raw)
