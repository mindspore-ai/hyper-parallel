# Copyright 2026 X-Square-Robot
# Copyright 2026 Huawei Technologies Co., Ltd (modifications)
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
# Derived from X-Square-Robot/wall-wm: wall_wm/utils/constant.py
# Modified by Huawei Technologies Co., Ltd. for HyperParallel integration.
# See ../NOTICE.txt and ../THIRD_PARTY_NOTICES.txt for provenance and third-party terms.
"""Canonical view slots and physical camera identifiers."""

from __future__ import annotations

VIEW_SLOT_KEYS = ["view1", "view2", "view3"]
PHYSICAL_VIEW_IDS: dict[str, int] = {
    "face_view": 1,
    "left_wrist_view": 0,
    "right_wrist_view": 2,
    "move1_view": 3,
    "move2_view": 4,
    "wall_view": 5,
    "top_view": 6,
    "third_view": 7,
    "side_view": 8,
    "left_side_view": 9,
    "right_side_view": 10,
    "camera_left_wrist": 11,
    "camera_right_wrist": 12,
    "global_view": 1,
    "multi_modal": 1,
}


def get_view_slot_keys(num_views: int) -> list[str]:
    """Return canonical view slot names for ``num_views`` cameras."""
    return [f"view{i + 1}" for i in range(max(0, int(num_views)))]


__all__ = ["VIEW_SLOT_KEYS", "PHYSICAL_VIEW_IDS", "get_view_slot_keys"]
