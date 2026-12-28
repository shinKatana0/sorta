"""Single-stream portable collection framing."""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any, BinaryIO, Callable

from .faults import Fault

MAGIC = b"GSCOLL1\n"
HEADER_JSON = 8192
PREFIX = struct.Struct(">8sQ32sI")
HEADER_BYTES = PREFIX.size + HEADER_JSON
MAX_PACKAGE = 32 * 1024 ** 3
MAX_RECORDS = 50_000
MAX_ENTITIES = 8 * 1024 ** 2
MAX_METADATA = 128 * 1024 ** 2
MAX_PREVIEW = 8 * 1024 ** 2
MAX_RECORD = 65536


class LargeCollectionLimit(Fault, ValueError):
    codes = ("E_LIMIT",)


class LargeCollectionWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.file: BinaryIO
        self.body = hashlib.sha256()
        self.metadata = hashlib.sha256()
        self.body_bytes = 0
        self.metadata_bytes = 0
        self.preview_bytes = 0
        self.preview_count = 0

    def __enter__(self) -> LargeCollectionWriter:
        self.file = self.path.open("xb", buffering=1024 * 1024)
        try:
            self.file.write(bytes(HEADER_BYTES))
        except BaseException:
            self.file.close()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        self.file.close()

    def _write(self, payload: bytes) -> None:
        self.body_bytes += len(payload)
        if self.body_bytes + HEADER_BYTES > MAX_PACKAGE:
            raise LargeCollectionLimit("Collection exceeds the 32 GiB package limit", "E_LIMIT")
        self.file.write(payload)
        self.body.update(payload)

    def entities(self, data: bytes) -> None:
        if len(data) > MAX_ENTITIES:
            raise LargeCollectionLimit("Entity data exceeds 8 MiB", "E_LIMIT")
        self.metadata.update(data)
        self._write(data)

    def record(self, line: bytes, preview: bytes) -> None:
        if not line.endswith(b"\n") or not 2 <= len(line) <= MAX_RECORD + 1 or len(preview) > MAX_PREVIEW:
            raise LargeCollectionLimit("Record or preview exceeds its size limit", "E_LIMIT")
        self.metadata_bytes += len(line)
        if self.metadata_bytes > MAX_METADATA:
            raise LargeCollectionLimit("Record metadata exceeds 128 MiB", "E_LIMIT")
        self.metadata.update(line)
        self._write(struct.pack(">I", len(line) - 1))
        self._write(line[:-1])
        if preview:
            self._write(preview)
            self.preview_bytes += len(preview)
            self.preview_count += 1

    def finish(self, **identity: Any) -> bytes:
        fields = dict(identity, preview_bytes=self.preview_bytes, preview_count=self.preview_count,
                      metadata_sha256=self.metadata.hexdigest())
        data = json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if not 1 <= len(data) <= HEADER_JSON:
            raise LargeCollectionLimit("Collection header exceeds its size limit", "E_LIMIT")
        header = PREFIX.pack(MAGIC, self.body_bytes, self.body.digest(), len(data)) + data.ljust(HEADER_JSON, b"\0")
        self.file.seek(0)
        self.file.write(header)
        self.file.flush()
        os.fsync(self.file.fileno())
        return header


def verify_written_collection(path: Path, header: bytes, check: Callable[[], None]) -> str:
    _, body_bytes, expected, _ = PREFIX.unpack_from(header)
    body = hashlib.sha256()
    whole = hashlib.sha256(header)
    with path.open("rb") as source:
        if source.read(HEADER_BYTES) != header or os.fstat(source.fileno()).st_size != body_bytes + HEADER_BYTES:
            raise ValueError("Staged collection header or length changed")
        while block := source.read(1024 * 1024):
            check()
            body.update(block)
            whole.update(block)
    if body.digest() != expected:
        raise ValueError("Staged collection digest mismatch")
    return whole.hexdigest()
