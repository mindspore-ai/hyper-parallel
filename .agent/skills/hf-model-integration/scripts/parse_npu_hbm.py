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
"""Read per-die HBM from npu-smi's labelled table; reject incomplete telemetry."""

import os
import re
import sys


def parse_hbm(text: str, expected_total: int = None) -> list:
    """Return (used, total) MB pairs from the HBM column, never other ratios.

    The supported table identifies each die by a numeric Chip/Device row and
    labels its HBM-Usage(MB) column. Unknown formats fail closed.
    """
    column = None
    card_header = False
    single_chip_rows = False
    pending_card = None
    ratio_index = 0
    ratio_count = 1
    values = []
    for line in text.splitlines():
        fields = line.split("|")
        if "Process id" in line:
            break
        if re.search(r"\bNPU\s+Name\b", line):
            card_header = True
            continue
        headers = [index for index, field in enumerate(fields)
                   if re.search(r"HBM[- ]Usage\s*\(MB\)", field, re.I)]
        if headers:
            if len(headers) != 1:
                raise ValueError("ambiguous HBM column")
            column = headers[0]
            single_chip_rows = card_header and fields[1].strip() == "Chip"
            usage_labels = list(re.finditer(r"[\w-]+[- ]Usage\s*\(MB\)", fields[column], re.I))
            ratio_count = len(usage_labels)
            ratio_index = next(index for index, label in enumerate(usage_labels)
                               if re.match(r"HBM[- ]Usage", label.group(), re.I))
            continue
        if not line.strip() or re.fullmatch(r"\s*[+|][+|=\-]+\s*", line):
            continue
        if len(fields) < 2:
            if column is not None:
                raise ValueError("unrecognized row in the device table")
            continue
        identity = fields[1].strip()
        # npu-smi interleaves card health rows and numeric Chip/Device rows.
        if card_header and re.fullmatch(r"\d+\s+(?:Ascend|910|310|950)[\w.-]*", identity):
            if single_chip_rows and pending_card is not None:
                raise ValueError("card is missing its labelled Chip HBM row")
            pending_card = identity.split()[0]
            continue
        if not re.fullmatch(r"\d+\s+\d+", identity):
            if single_chip_rows and identity.isdecimal() and pending_card is not None:
                pass
            elif column is not None:
                raise ValueError("incomplete or unrecognized device identity")
            else:
                continue
        used, total = _read_hbm_usage(column, fields, expected_total, ratio_index, ratio_count)
        values.append((used, total))
        pending_card = None
    if single_chip_rows and pending_card is not None:
        raise ValueError("card is missing its labelled Chip HBM row")
    if not values:
        raise ValueError("no labelled HBM device rows parsed")
    return values


def _read_hbm_usage(column, fields, expected_total, ratio_index=0, ratio_count=1):
    if column is None or column >= len(fields):
        raise ValueError("device row without an HBM header/column")
    # Some releases combine AICore, host memory and HBM in one pipe-delimited cell.
    matches = list(re.finditer(r"(\d+)\s*/\s*(\d+)", fields[column]))
    remaining = re.sub(r"\d+\s*/\s*\d+", "", fields[column])
    if len(matches) != ratio_count or not re.fullmatch(r"\s*(?:\d+(?:\.\d+)?)?\s*", remaining):
        raise ValueError("unreadable HBM in a device row")
    used, total = map(int, matches[ratio_index].groups())
    if total <= 0 or used > total:
        raise ValueError("invalid HBM used/total values")
    if expected_total is not None and total != expected_total:
        raise ValueError("observed HBM capacity differs from HBM_TOTAL_MB")
    return used, total


def main() -> int:
    """Print used MB per die only after validating the entire supported table."""
    try:
        expected = os.environ.get("HBM_TOTAL_MB")
        total = int(expected) if expected else None
        if total is not None and total <= 0:
            raise ValueError("HBM_TOTAL_MB must be positive")
        values = parse_hbm(sys.stdin.read(), total)
    except ValueError as exc:
        print(f"HBM parse failed: {exc}", file=sys.stderr)
        return 2
    for used, _ in values:
        print(used)
    return 0


if __name__ == "__main__":
    sys.exit(main())
