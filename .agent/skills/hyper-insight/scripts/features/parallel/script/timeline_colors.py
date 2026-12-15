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
"""Portable light-theme colors adapted from the archived msinsight frontend.

AscendUnit.tsx uses the event name (cname only for simulation), and
colorUtils.ts sums 31 * UTF-16 code units modulo the ordered palette length.
Free has no special gray override in that path. Domain colors are the user's
reference illustrations, which also match the original light theme tokens.
"""

PALETTE = [
    ("deepBlue", "#0062DC"),
    ("coralRed", "#FF5432"),
    ("tealGreen", "#279C6E"),
    ("aquaBlue", "#34B1B9"),
    ("raspberryPink", "#D53F78"),
    ("vividBlue", "#0077FF"),
    ("vividRed", "#FD2F2F"),
    ("royalPurple", "#6037DB"),
    ("skyBlue", "#2F9CE0"),
    ("sunsetOrange", "#EE891D"),
    ("amethystPurple", "#AA38CE"),
    ("limeGreen", "#75A105"),
]
DOMAIN_COLORS = {
    "PP": "#279C6E",
    "DP": "#FD2F2F",
    "EP": "#0062DC",
    "CP": "#FF5432",
    "TP": "#6037DB",
    "GLOBAL": "#EE891D",
}
DOMAIN_COLORS.update(
    {
        "CP-Shard": "#087E83",
        "TP-EP": "#B86219",
        "DP-Replica": "#496BC2",
        "TP-Extend-EP": "#AA38CE",
        "DP-Modulo-EP": "#34B1B9",
        "DP-With-CP": "#2F9CE0",
        "DP-With-CP-Modulo-EP": "#75A105",
        "unresolved": "#8795A6",
    }
)


def color_config():
    return {
        "theme": "light",
        "rule": "sum(31 * UTF16_code_unit(name)) % 12",
        "palette": [{"key": key, "value": value} for key, value in PALETTE],
        "domains": DOMAIN_COLORS,
        "free_color": PALETTE[(31 * sum(map(ord, "Free"))) % len(PALETTE)][1],
        "sources": ["AscendUnit.tsx", "colorUtils.ts", "utils.ts", "light.ts"],
        "global_note": "GLOBAL使用用户image-8.png主色RGB(238,137,29)，即#EE891D。",
    }
