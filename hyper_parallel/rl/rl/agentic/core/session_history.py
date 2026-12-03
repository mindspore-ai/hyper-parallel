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
"""Disk-backed released session identities with a bounded SQLite cache."""

import sqlite3
import threading


class ReleasedSessions:
    """Preserve lifetime ID uniqueness without a growing Python set."""

    def __init__(self) -> None:
        """Create a temporary database with a bounded page cache."""
        self._lock = threading.RLock()
        self._db = sqlite3.connect("", check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA cache_size=-64")
        self._db.execute("PRAGMA journal_mode=OFF")
        self._db.execute("CREATE TABLE released (id TEXT PRIMARY KEY) WITHOUT ROWID")

    def __contains__(self, identity: str) -> bool:
        """Check lifetime release history without loading it into memory."""
        with self._lock:
            return self._db.execute("SELECT 1 FROM released WHERE id=?", (identity,)).fetchone() is not None

    def add(self, identity: str) -> None:
        """Record a release even if its registration response was lost."""
        with self._lock:
            self._db.execute("INSERT OR IGNORE INTO released VALUES (?)", (identity,))

    def close(self) -> None:
        """Close and remove the temporary database."""
        with self._lock:
            self._db.close()
