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
"""Publish complete indexed Dataset cache files on shared storage."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import BinaryIO
from uuid import uuid4

import numpy as np


@contextmanager
def atomic_cache_writer(path: str) -> Iterator[BinaryIO]:
    """Publish a cache file only after its writer succeeds."""
    temporary = f"{path}.{uuid4().hex}.tmp"
    try:
        with open(temporary, "xb") as stream:
            yield stream
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def publish_cache_file(path: str, value: np.ndarray | str) -> None:
    """Write a complete training index array or its description."""
    with atomic_cache_writer(path) as stream:
        if isinstance(value, str):
            stream.write(value.encode("utf-8"))
        else:
            np.save(stream, value, allow_pickle=False)
