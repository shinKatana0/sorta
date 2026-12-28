"""Regenerable previews indexed by verified source bytes and encoding rules."""
from __future__ import annotations

import hashlib
import sqlite3
import time
from pathlib import Path

from PIL import __version__ as pillow_version
from pillow_heif import __version__ as heif_version

from .portable_preview import QUALITIES

DEFAULT_BYTES = 4 * 1024 ** 3
RENDER_VERSION = 1
Preview = tuple[bytes, int, int]


class PortablePreviewCache:
    def __init__(self, catalog: Path, limit: int = DEFAULT_BYTES) -> None:
        self.path = self.location(catalog)
        self.limit = limit
        self.connection = sqlite3.connect(self.path, timeout=2)
        try:
            self.connection.execute("PRAGMA auto_vacuum=INCREMENTAL")
            self.page_size = self.connection.execute("PRAGMA page_size").fetchone()[0]
            self.connection.execute(f"PRAGMA max_page_count={max(16, limit // self.page_size)}")
            self.connection.executescript(
                """CREATE TABLE IF NOT EXISTS previews (
                   cache_key TEXT PRIMARY KEY, data BLOB NOT NULL, digest TEXT NOT NULL,
                   width INTEGER NOT NULL, height INTEGER NOT NULL, used INTEGER NOT NULL);
                   CREATE INDEX IF NOT EXISTS previews_lru ON previews(used, cache_key);"""
            )
        except BaseException:
            self.connection.close()
            raise

    def close(self) -> None:
        self.connection.close()

    @staticmethod
    def location(catalog: Path) -> Path:
        return catalog.with_name(catalog.name + ".exchange-previews.sqlite3")

    @staticmethod
    def key(source_sha: str, kind: str, preset: str) -> str:
        edge, quality = QUALITIES[preset]
        rules = f"{RENDER_VERSION}:{pillow_version}:{heif_version}:{kind}:{preset}:{edge}:{quality}"
        return hashlib.sha256(f"{rules}:{source_sha}".encode("ascii")).hexdigest()

    def get(self, key: str, preset: str) -> Preview | None:
        with self.connection:
            result = self.connection.execute(
                "SELECT data,digest,width,height FROM previews WHERE cache_key=? AND length(data)<=8388608", (key,)
            ).fetchone()
            if result is None:
                return None
            data, digest, width, height = result
            edge, _ = QUALITIES[preset]
            if (not isinstance(data, bytes) or not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9")
                    or hashlib.sha256(data).hexdigest() != digest
                    or not isinstance(width, int) or not isinstance(height, int) or not (1 <= width <= edge and 1 <= height <= edge)):
                self.connection.execute("DELETE FROM previews WHERE cache_key=?", (key,))
                return None
            self.connection.execute("UPDATE previews SET used=? WHERE cache_key=?", (time.time_ns(), key))
            return data, width, height

    def put(self, key: str, preview: Preview) -> None:
        data, width, height = preview
        if len(data) + 8 * self.page_size > self.limit or len(data) > 8 * 1024 ** 2:
            return
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            self.connection.execute("DELETE FROM previews WHERE cache_key=?", (key,))
            while True:
                pages = self.connection.execute("PRAGMA page_count").fetchone()[0]
                free = self.connection.execute("PRAGMA freelist_count").fetchone()[0]
                if (pages - free + 8) * self.page_size + len(data) <= self.limit:
                    break
                removed = self.connection.execute(
                    "DELETE FROM previews WHERE cache_key IN (SELECT cache_key FROM previews ORDER BY used,cache_key LIMIT 16)"
                )
                if not removed.rowcount:
                    return
            self.connection.execute("INSERT INTO previews VALUES(?,?,?,?,?,?)",
                                    (key, data, hashlib.sha256(data).hexdigest(), width, height, time.time_ns()))

    def usage(self) -> dict[str, int]:
        count, bytes_used = self.connection.execute("SELECT count(*), coalesce(sum(length(data)),0) FROM previews").fetchone()
        return {"entries": count, "bytes": bytes_used, "disk_bytes": self.path.stat().st_size, "limit": self.limit}

    def clear(self) -> None:
        with self.connection:
            self.connection.execute("DELETE FROM previews")
        for _ in self.connection.execute("PRAGMA incremental_vacuum"):
            pass
