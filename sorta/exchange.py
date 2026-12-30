"""Exact-selection collection packages and recoverable producer publication."""
from __future__ import annotations

import argparse
import contextlib
import copy
import errno
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import sys
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator

from .db import connect
from .faults import Fault
from .large_collection import (
    MAX_PACKAGE, MAX_RECORDS, LargeCollectionLimit, LargeCollectionWriter, verify_written_collection,
)
from .portable_cache import PortablePreviewCache, Preview
from .portable_preview import QUALITIES, SOURCE_BYTES, render_preview

MAX_INT = 9007199254740991
ARCHIVE_BYTES = 64 * 1024 * 1024
RAW_EXTENSIONS = {".cr2", ".cr3", ".nef", ".arw", ".dng", ".orf", ".rw2", ".raf"}
_WINDOWS_LOCK_RELEASE_GRACE = 0.5
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


class ExchangeError(Fault, ValueError):
    codes = ('CANCELLED', 'E_BUSY', 'E_COLLECTION', 'E_HASH_ALGORITHM', 'E_INTEGRITY', 'E_LIMIT', 'E_LOCATOR', 'E_METADATA', 'E_NO_PREVIEWS', 'E_OUTPUT', 'E_OUTPUT_EXISTS', 'E_PROFILE', 'E_STORAGE', 'REFUSE_CHANGED_CONTENT', 'REFUSE_FORBIDDEN', 'REFUSE_SELECTION', 'REFUSE_STALE')


def _json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def tokens_for(conn: sqlite3.Connection, file_ids: list[int]) -> dict[int, dict]:
    result: dict[int, dict] = {}
    for offset in range(0, len(file_ids), 500):
        part = file_ids[offset:offset + 500]
        marks = ",".join("?" for _ in part)
        for row in conn.execute(
            f"SELECT t.file_id,t.incarnation,t.version,i.generation FROM exchange_row_tokens t "
            f"CROSS JOIN exchange_index_identity i WHERE t.file_id IN ({marks})", part,
        ):
            result[int(row[0])] = {"index_generation": row[3], "row_incarnation": row[1],
                                   "row_version": int(row[2])}
    return result


def attach_tokens(conn: sqlite3.Connection, items: list[dict]) -> list[dict]:
    tokens = tokens_for(conn, [int(item["file_id"]) for item in items])
    return [{**item, "exchange_token": tokens.get(int(item["file_id"]))} for item in items]


def selected_rows(conn: sqlite3.Connection, selected: object,
                  forbidden: set[str] | None = None, limit: int = 10000) -> list[dict]:
    if not isinstance(selected, list) or not 1 <= len(selected) <= limit:
        raise ExchangeError("REFUSE_SELECTION", "REFUSE_SELECTION")
    ids: list[int] = []
    for item in selected:
        if not isinstance(item, dict) or set(item) != {"row_id", "token"}:
            raise ExchangeError("REFUSE_SELECTION", "REFUSE_SELECTION")
        raw = item["row_id"]
        token = item["token"]
        if not isinstance(raw, str) or not raw.isascii() or not raw.isdecimal() or not 1 <= len(raw) <= 19 or not 1 <= int(raw) <= 9223372036854775807:
            raise ExchangeError("REFUSE_SELECTION", "REFUSE_SELECTION")
        if not isinstance(token, dict) or set(token) != {"index_generation", "row_incarnation", "row_version"} or type(token["row_version"]) is not int or not 1 <= token["row_version"] <= MAX_INT:
            raise ExchangeError("REFUSE_SELECTION", "REFUSE_SELECTION")
        try:
            if any(not isinstance(token[k], str) or str(uuid.UUID(token[k])) != token[k] for k in ("index_generation", "row_incarnation")):
                raise ValueError("noncanonical token")
        except (ValueError, AttributeError) as exc:
            raise ExchangeError("REFUSE_SELECTION", "REFUSE_SELECTION") from exc
        ids.append(int(raw))
    if len(set(ids)) != len(ids):
        raise ExchangeError("REFUSE_SELECTION", "REFUSE_SELECTION")
    tokens = tokens_for(conn, ids)
    if any(item["token"] != tokens.get(fid) for item, fid in zip(selected, ids)):
        raise ExchangeError("REFUSE_STALE", "REFUSE_STALE")
    forbidden = {"document"} | (forbidden or set())
    found: dict[int, dict] = {}
    for offset in range(0, len(ids), 500):
        part = ids[offset:offset + 500]
        marks = ",".join("?" for _ in part)
        for row in conn.execute(
            f"SELECT f.*,mc.verdict FROM files f LEFT JOIN media_class mc ON mc.file_id=f.id "
            f"WHERE f.id IN ({marks})", part,
        ):
            found[int(row["id"])] = dict(row)
    if len(found) != len(ids):
        raise ExchangeError("REFUSE_STALE", "REFUSE_STALE")
    if any(found[fid]["verdict"] in forbidden or found[fid]["media_type"] not in {"photo", "raw", "video"} for fid in ids):
        raise ExchangeError("REFUSE_FORBIDDEN", "REFUSE_FORBIDDEN")
    return [found[fid] for fid in ids]


def _capture(value: str | None, source: str | None = None,
             confidence: str | None = None) -> dict:
    unknown = {"value": None, "precision": "unknown", "utc_offset_minutes": None,
               "source": "unknown", "confidence": "unknown"}
    if not value:
        return unknown
    if source not in {"exif", "filename", "mtime", "manual"}:
        return unknown
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.microsecond:
            raise ValueError("subsecond precision is not representable")
    except ValueError as exc:
        raise ExchangeError("capture date", "E_METADATA") from exc
    date_only = len(value) == 10
    offset = parsed.utcoffset()
    if offset is not None and (offset.total_seconds() % 60 or abs(offset.total_seconds()) > 840 * 60):
        raise ExchangeError("capture offset", "E_METADATA")
    return {"value": parsed.date().isoformat() if date_only else parsed.replace(tzinfo=None).isoformat(timespec="seconds"),
            "precision": "date" if date_only else "second",
            "utc_offset_minutes": None if date_only or offset is None else int(offset.total_seconds() / 60),
            "source": source,
            "confidence": confidence if confidence in {"high", "medium", "low"} else "unknown"}


def _point(lat: object, lon: object) -> dict | None:
    if lat is None and lon is None:
        return None
    if lat is None or lon is None:
        raise ExchangeError("incomplete GPS", "E_METADATA")
    a, b = float(lat), float(lon)  # type: ignore[arg-type]
    if not math.isfinite(a) or not math.isfinite(b) or not -90 <= a <= 90 or not -180 <= b <= 180:
        raise ExchangeError("GPS", "E_METADATA")
    return {"latitude": a, "longitude": b}


def _place(row: dict) -> dict:
    country = row.get("country")
    return {"country_code": country.upper() if country else None,
            "region": row.get("region"), "city": row.get("city"),
            "geonames_id": row.get("city_geonameid") or row.get("region_geonameid")}


def _event_time(conn: sqlite3.Connection, event: sqlite3.Row, field: str) -> dict:
    value = event[field]
    if event["origin"] == "manual":
        return _capture(value, "manual")
    row = conn.execute("SELECT f.taken_at_source,f.taken_at_confidence FROM files f JOIN event_files ef ON ef.file_id=f.id WHERE ef.event_id=? AND f.taken_at=? LIMIT 1",
                       (event["id"], value)).fetchone()
    return _capture(value, row[0], row[1]) if row and row[0] else _capture(None)


def _metadata(conn: sqlite3.Connection, rows: list[dict], generation: str, portable: bool = False) -> tuple[list[dict], dict]:
    records, people, events = [], {}, {}
    for row in rows:
        fid = row["id"]
        if type(row["size"]) is not int or not 0 <= row["size"] <= MAX_INT:
            raise ExchangeError("indexed byte length", "E_METADATA")
        path = str(Path(row["path"]).resolve())
        if not portable and (len(path) > 4096 or re.fullmatch(r"[A-Za-z]:\\(?:[^<>:\"/|?*\x00-\x1f\\]+\\)*[^<>:\"/|?*\x00-\x1f\\]+", path) is None):
            raise ExchangeError("Windows reference path required", "E_LOCATOR")
        reserved = {"CON", "PRN", "AUX", "NUL"} | {f"{p}{n}" for p in ("COM", "LPT") for n in range(1, 10)}
        if not portable and any(c in {".", ".."} or c.endswith((".", " ")) or c.split(".")[0].upper() in reserved for c in path[3:].split("\\")):
            raise ExchangeError("unsupported original path", "E_LOCATOR")
        reference = {"index_generation": generation, "row_id": str(fid)}
        native = None
        if row["hash"] and row["hash_algo"] not in {"sha256", "blake3"}:
            raise ExchangeError("unsupported indexed digest", "E_METADATA")
        if row["hash"] and row["hash_algo"] in {"sha256", "blake3"}:
            if re.fullmatch("[0-9a-f]{64}", row["hash"]) is None:
                raise ExchangeError("indexed digest", "E_METADATA")
            native = {"algorithm": row["hash_algo"], "value": row["hash"], "evidence": "indexed"}
        kind = "raw" if portable and Path(path).suffix.lower() in RAW_EXTENSIONS else row["media_type"]
        r: dict[str, Any] = {"record_id": "r" + str(fid), "kind": kind, "display_name": Path(row["path"]).name,
             "producer_ref": reference,
             "original": {"locator": None if portable else {"type": "windows_path", "value": path},
                          "availability": "unknown", "indexed_bytes": row["size"], "native_digest": native, "content": None},
             "capture": _capture(row["taken_at"], row["taken_at_source"], row["taken_at_confidence"]),
             "original_gps": None, "inferred_places": [], "manual_place": None, "layout_decision": None,
             "derived": None, "people": [], "events": [], "classifications": [], "preview": None, "extensions": {}}
        point = _point(row["gps_lat"], row["gps_lon"])
        if not portable and row["taken_at"] and r["capture"]["value"] is None:
            r["extensions"]["sorta.capture_raw"] = row["taken_at"]
        restored = conn.execute("SELECT * FROM restored_files WHERE file_id=?", (fid,)).fetchone()
        if restored:
            parent = {"index_generation": generation, "row_id": str(restored["source_file_id"])}
            r["derived"] = {"source": parent, "operation": restored["model"], "inherited_gps": point,
                            "inherited_fields": [{"field": f, "source": parent} for f in (["capture"] + (["gps"] if point else []))]}
        elif point:
            r["original_gps"] = {"point": point, "evidence": "current_file_metadata"}
        place = conn.execute("SELECT * FROM places WHERE file_id=?", (fid,)).fetchone()
        if place and place["confidence"] not in {"exact_gps", "unknown"}:
            method = {"session_inferred": "session", "trip_inferred": "trip", "path_inferred": "path", "visual": "visual"}.get(place["confidence"])
            if method:
                r["inferred_places"] = [{"place": _place(dict(place)), "method": method, "confidence": "unknown"}]
        manual = conn.execute("SELECT * FROM manual_places WHERE file_id=?", (fid,)).fetchone()
        if manual:
            r["manual_place"] = {"place": _place(dict(manual)), "assigned_at": None}
        override = conn.execute("SELECT * FROM manual_overrides WHERE file_id=?", (fid,)).fetchone()
        if override:
            r["layout_decision"] = {"action": override["action"], "target": override["target"]}
        for cluster in conn.execute("SELECT DISTINCT cluster_id FROM faces WHERE file_id=? AND bbox<>'[]'", (fid,)):
            cid, seen = cluster[0], set()
            while cid is not None and cid not in seen:
                seen.add(cid)
                c = conn.execute("SELECT * FROM face_clusters WHERE id=?", (cid,)).fetchone()
                if c is None:
                    break
                if c["merged_into"] is None:
                    if c["label"]:
                        pid = "p" + str(cid)
                        people[pid] = {"person_id": pid, "name": c["label"]}
                        if pid not in r["people"]:
                            r["people"].append(pid)
                    break
                cid = c["merged_into"]
        for event in conn.execute("SELECT e.* FROM events e JOIN event_files ef ON ef.event_id=e.id WHERE ef.file_id=? ORDER BY e.id", (fid,)):
            eid = "e" + str(event["id"])
            r["events"].append(eid)
            events[eid] = {"event_id": eid, "name": event["name"], "origin": event["origin"],
                           "name_is_manual": bool(event["name_is_manual"]),
                           "started": _event_time(conn, event, "started_at"),
                           "ended": _event_time(conn, event, "ended_at")}
            if events[eid]["started"]["value"] is None or events[eid]["ended"]["value"] is None:
                r["extensions"].setdefault("sorta.event_bounds", []).append({"event_id": eid, "started_at": event["started_at"], "ended_at": event["ended_at"]})
        classification = conn.execute("SELECT * FROM media_class WHERE file_id=?", (fid,)).fetchone()
        if classification:
            score = classification["score"]
            r["classifications"] = [{"label": classification["verdict"], "source": classification["source"] if classification["source"] in {"manual", "heuristic"} else "model",
                                     "confidence": score if score is not None and 0 <= score <= 1 else None}]
        records.append(r)
    return records, {"people": list(people.values()), "events": list(events.values())}


def _check_json(value: object, depth: int = 0) -> None:
    if depth > 32:
        raise ExchangeError("JSON depth", "E_LIMIT")
    if isinstance(value, str):
        if len(value) > 4096 or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in value):
            raise ExchangeError("invalid protocol string", "E_METADATA")
    elif isinstance(value, dict):
        for k, v in value.items():
            if k in {"people", "events"} and isinstance(v, list) and all(isinstance(x, str) for x in v) and len(v) > 256:
                raise ExchangeError("record associations", "E_LIMIT")
            if k in {"name", "display_name", "operation", "row_id", "target", "city", "region", "label"} and isinstance(v, str) and not 1 <= len(v) <= 1024:
                raise ExchangeError("field string length", "E_METADATA")
            if k == "country_code" and v is not None and (not isinstance(v, str) or re.fullmatch("[A-Z]{2}", v) is None):
                raise ExchangeError("country code", "E_METADATA")
            if k == "geonames_id" and v is not None and (type(v) is not int or not 0 <= v <= MAX_INT):
                raise ExchangeError("place identifier", "E_METADATA")
            _check_json(k, depth + 1)
            _check_json(v, depth + 1)
    elif isinstance(value, list):
        for v in value:
            _check_json(v, depth + 1)
    elif isinstance(value, (float, int)) and not isinstance(value, bool) and (not math.isfinite(value) or isinstance(value, int) and abs(value) > MAX_INT):
        raise ExchangeError("invalid number", "E_METADATA")


def _file_hash(path: Path, cancel: threading.Event, native: dict | None,
               progress: Callable[[dict], None], source_copy: BinaryIO | None = None) -> tuple[str, int]:
    h = hashlib.sha256()
    other = None
    with path.open("rb") as handle:
        if native and native["algorithm"] == "blake3":
            try:
                import blake3
            except ImportError as exc:
                raise ExchangeError("BLAKE3 unavailable for indexed content verification", "E_HASH_ALGORITHM") from exc
            other = blake3.blake3()
        before = os.fstat(handle.fileno())
        total = 0
        while block := handle.read(1 << 20):
            if cancel.is_set():
                raise ExchangeError("CANCELLED", "CANCELLED")
            h.update(block)
            if other:
                other.update(block)
            total += len(block)
            if source_copy is not None:
                if total > SOURCE_BYTES:
                    raise ExchangeError("Original grew during capture", "REFUSE_CHANGED_CONTENT")
                source_copy.write(block)
            progress({"phase": "hashing", "hashed_bytes": total})
        after = os.fstat(handle.fileno())
    current = path.stat()
    def fingerprint(s: os.stat_result) -> tuple:
        return (s.st_size, s.st_mtime_ns, s.st_ino)
    if fingerprint(before) != fingerprint(after) or fingerprint(before) != fingerprint(current) or before.st_ctime_ns != after.st_ctime_ns or total != before.st_size:
        raise ExchangeError("REFUSE_CHANGED_CONTENT", "REFUSE_CHANGED_CONTENT")
    digest = h.hexdigest()
    if native and (other.hexdigest() if other else digest) != native["value"]:
        raise ExchangeError("REFUSE_CHANGED_CONTENT", "REFUSE_CHANGED_CONTENT")
    return digest, total


@contextlib.contextmanager
def _publication_lock(db_path: Path) -> Iterator[None]:
    key = str(db_path.resolve())
    with _locks_guard:
        lock = _locks.setdefault(key, threading.Lock())
    if not lock.acquire(blocking=False):
        raise ExchangeError("E_BUSY", "E_BUSY")
    try:
        with Path(key + ".exchange.lock").open("a+b") as handle:
            handle.seek(0)
            if sys.platform == "win32":
                import msvcrt
                if os.fstat(handle.fileno()).st_size == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                deadline = time.monotonic() + _WINDOWS_LOCK_RELEASE_GRACE
                while True:
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        if exc.errno != errno.EACCES or time.monotonic() >= deadline:
                            raise ExchangeError("E_BUSY", "E_BUSY") from exc
                        time.sleep(0.02)
            else:
                import fcntl
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise ExchangeError("E_BUSY", "E_BUSY") from exc
            try:
                from .recovery import Busy, writer
                try:
                    with writer(db_path):
                        yield
                except Busy as exc:
                    raise ExchangeError("E_BUSY", "E_BUSY") from exc
            finally:
                if sys.platform == "win32":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        lock.release()


def _recover(conn: sqlite3.Connection) -> None:
    for row in conn.execute("SELECT * FROM exchange_exports WHERE state IN ('Reserved','Staged')").fetchall():
        output, temporary = Path(row["output"]), Path(row["temporary"])
        published = False
        if row["package_sha256"] and output.is_file():
            with output.open("rb") as handle:
                published = hashlib.file_digest(handle, "sha256").hexdigest() == row["package_sha256"]
        if published:
            conn.execute("UPDATE exchange_exports SET state='Published' WHERE snapshot_id=?", (row["snapshot_id"],))
            conn.execute("UPDATE exchange_collections SET last_revision=max(last_revision,?) WHERE collection_id=?", (row["revision"], row["collection_id"]))
        else:
            if temporary.parent == output.parent and temporary.name == output.name + "." + row["snapshot_id"] + ".tmp":
                temporary.unlink(missing_ok=True)
            conn.execute("UPDATE exchange_exports SET state='Failed' WHERE snapshot_id=?", (row["snapshot_id"],))
        if temporary.parent == output.parent and temporary.name == output.name + "." + row["snapshot_id"] + ".tmp":
            temporary.with_suffix(".source").unlink(missing_ok=True)
    conn.commit()


def collections(db_path: str | Path) -> list[dict]:
    conn = connect(db_path)
    try:
        return [dict(r) for r in conn.execute("SELECT c.*, (SELECT output FROM exchange_exports e WHERE e.collection_id=c.collection_id AND e.state='Published' ORDER BY revision DESC LIMIT 1) AS last_output FROM exchange_collections c ORDER BY title,collection_id")]
    finally:
        conn.close()


def _entry(name: str, value: bytes) -> dict:
    return {"path": name, "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}


def _write_member(package: zipfile.ZipFile, name: str, value: bytes) -> None:
    now = datetime.now(timezone.utc)
    info = zipfile.ZipInfo(name, (now.year, now.month, now.day, now.hour, now.minute, now.second))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    package.writestr(info, value)


def _check_size(inventory: list[dict]) -> None:
    # STORE, no extra fields/descriptors or ZIP64. Include local and central headers and EOCD.
    if 22 + sum(item["bytes"] + 76 + 2 * len(item["path"]) for item in inventory) > ARCHIVE_BYTES:
        raise ExchangeError("Package exceeds 64 MiB", "E_LIMIT")


def _destination_matches(output: Path, expected: str | None, limit: int = ARCHIVE_BYTES) -> bool:
    if not output.exists():
        return expected is None
    if expected is None or not output.is_file() or output.stat().st_size > limit:
        return False
    with output.open("rb") as existing:
        return hashlib.file_digest(existing, "sha256").hexdigest() == expected


def _finish_zip(package: zipfile.ZipFile, records: list[dict], entities: dict, inventory: list[dict],
                collection: str, snapshot: str, revision: int, title: str, profile: str,
                portable: bool, progress: Callable[[dict], None]) -> tuple[bytes, dict]:
    _check_json(records)
    _check_json(entities)
    lines = [_json(record) for record in records]
    if any(len(line) - 1 > 65536 for line in lines):
        raise ExchangeError("record line", "E_LIMIT")
    members = {"media.jsonl": b"".join(lines)}
    if entities["people"] or entities["events"]:
        members["entities.json"] = _json(entities)
    if len(members["media.jsonl"]) > 33554432 or len(members.get("entities.json", b"")) > 8388608:
        raise ExchangeError("metadata", "E_LIMIT")
    inventory += [_entry(name, value) for name, value in members.items()]
    manifest = {"format": "sorta-geostack-exchange", "version": {"major": 1, "minor": 0},
                "collection_id": collection, "snapshot_id": snapshot, "revision": revision,
                "display_name": title.strip(), "producer": {"name": "Sorta", "version": "0.6.0"},
                "created_at": _stamp(), "profile": profile, "required_capabilities": ["previews"] if portable else [],
                "optional_capabilities": [], "record_count": len(records),
                "inventory": sorted(inventory, key=lambda item: item["path"]), "extensions": {}}
    _check_json(manifest)
    data = _json(manifest)
    if len(data) > 1048576:
        raise ExchangeError("manifest", "E_LIMIT")
    _check_size([*inventory, _entry("manifest.json", data)])
    progress({"phase": "writing"})
    for name, value in [("manifest.json", data), *sorted(members.items())]:
        _write_member(package, name, value)
    return data, manifest


def _validate_zip(path: Path, manifest_bytes: bytes, manifest: dict) -> None:
    with zipfile.ZipFile(path) as package:
        if package.testzip() is not None or package.read("manifest.json") != manifest_bytes:
            raise ExchangeError("E_INTEGRITY", "E_INTEGRITY")
        for item in manifest["inventory"]:
            value = package.read(item["path"])
            if len(value) != item["bytes"] or hashlib.sha256(value).hexdigest() != item["sha256"]:
                raise ExchangeError("E_INTEGRITY", "E_INTEGRITY")


def _verify_large(path: Path, header: bytes, check: Callable[[], None]) -> str:
    try:
        return verify_written_collection(path, header, check)
    except ExchangeError:
        raise
    except ValueError as error:
        raise ExchangeError(str(error), "E_INTEGRITY") from error


def _capture_member(row: dict, record: dict, copied: Path | None, quality: str,
                    cancel: threading.Event, progress: Callable[[dict], None],
                    cache: PortablePreviewCache | None = None, metrics: dict[str, int] | None = None,
                    ) -> tuple[tuple[str, int] | None, Preview | None]:
    path = Path(row["path"])
    native = record["original"]["native_digest"]
    kind = record["kind"]
    cached: Preview | None = None
    if copied and cache and native and native["algorithm"] == "sha256":
        with contextlib.suppress(sqlite3.Error, OSError):
            cached = cache.get(cache.key(native["value"], kind, quality), quality)
    with contextlib.ExitStack() as owned:
        with contextlib.ExitStack() as resources:
            sink = resources.enter_context(copied.open("xb")) if copied and cached is None else None
            if copied and sink:
                owned.callback(copied.unlink, missing_ok=True)
            try:
                if native is None:
                    current = path.stat()
                    if current.st_size != row["size"] or current.st_mtime != row["mtime"]:
                        raise ExchangeError("Original differs from indexed stat", "REFUSE_CHANGED_CONTENT")
                identity = _file_hash(path, cancel, native, progress, sink)
            except (FileNotFoundError, PermissionError):
                return None, None
        if copied and not cancel.is_set():
            progress({"phase": "previews"})
            key = cache.key(identity[0], kind, quality) if cache else None
            if cached is None and cache and key and (not native or native["algorithm"] != "sha256"):
                with contextlib.suppress(sqlite3.Error, OSError):
                    cached = cache.get(key, quality)
            if cached is not None:
                if metrics is not None:
                    metrics["cache_hits"] += 1
                return identity, cached
            started = time.perf_counter_ns()
            preview = render_preview(copied, kind, quality)
            if metrics is not None:
                metrics["cache_misses"] += 1
                metrics["render_ns"] += time.perf_counter_ns() - started
            if cache and key and preview and not cancel.is_set():
                with contextlib.suppress(sqlite3.Error, OSError):
                    cache.put(key, preview)
            return identity, preview
        return identity, None


def export_selection(db_path: str | Path, selected: object, output: str | Path, title: str,
                     collection_id: str | None = None, *, cfg: Any = None,
                     profile: str = "references", quality: str = "balanced",
                     cancel: threading.Event | None = None,
                     progress: Callable[[dict], None] | None = None,
                     checkpoint: Callable[[str], None] | None = None) -> dict:
    cancel = cancel or threading.Event()
    progress = progress or (lambda _: None)
    checkpoint = checkpoint or (lambda _: None)
    if profile not in ("references", "previews", "large") or quality not in QUALITIES:
        raise ExchangeError("Unknown package profile or preview quality", "E_PROFILE")
    large = profile == "large"
    portable = profile != "references"
    family = "previews" if portable else "references"
    selection_limit = MAX_RECORDS if large else 10000
    package_limit = MAX_PACKAGE if large else ARCHIVE_BYTES
    if not isinstance(selected, list) or not 1 <= len(selected) <= selection_limit:
        raise ExchangeError("REFUSE_SELECTION", "REFUSE_SELECTION")
    selected = copy.deepcopy(selected)
    output = Path(output).expanduser().resolve()
    if output.suffix.lower() != (".gscollection" if large else ".zip") or not output.parent.is_dir() or not title.strip() or len(title) > 1024:
        raise ExchangeError("Choose an existing folder and the appropriate collection filename", "E_OUTPUT")
    def check_cancelled() -> None:
        if cancel.is_set():
            raise ExchangeError("CANCELLED", "CANCELLED")
    forbidden = set(cfg.vlm.exclude_classes) if cfg is not None else set()
    with _publication_lock(Path(db_path)):
        conn = connect(db_path)
        temporary: Path | None = None
        cache: PortablePreviewCache | None = None
        metrics = {"cache_hits": 0, "cache_misses": 0, "render_ns": 0}
        sid = str(uuid.uuid4())
        published = False
        try:
            _recover(conn)
            conn.execute("BEGIN IMMEDIATE")
            rows = selected_rows(conn, selected, forbidden, selection_limit)
            generation = conn.execute("SELECT generation FROM exchange_index_identity").fetchone()[0]
            records, entities = _metadata(conn, rows, generation, portable)
            if len(entities["people"]) + len(entities["events"]) > 20000:
                raise ExchangeError("entities", "E_LIMIT")
            if collection_id is None:
                collection_id = str(uuid.uuid4())
                conn.execute("INSERT INTO exchange_collections(collection_id,title,profile) VALUES(?,?,?)", (collection_id, title.strip(), family))
            c = conn.execute("SELECT * FROM exchange_collections WHERE collection_id=?", (collection_id,)).fetchone()
            if c is None:
                raise ExchangeError("unknown collection", "E_COLLECTION")
            if c["profile"] != family:
                raise ExchangeError("Choose a collection with the same profile", "E_PROFILE")
            prior_output = None
            if portable and output.exists():
                previous = conn.execute(
                    "SELECT package_sha256 FROM exchange_exports WHERE output=? COLLATE NOCASE AND state='Published' "
                    "AND collection_id=? ORDER BY revision DESC LIMIT 1", (str(output), collection_id),
                ).fetchone()
                prior_output = previous["package_sha256"] if previous else None
                if not _destination_matches(output, prior_output, package_limit):
                    raise ExchangeError("Choose a new path or this collection's prior portable export", "E_OUTPUT_EXISTS")
            revision = c["next_revision"]
            if revision > MAX_INT:
                raise ExchangeError("revision", "E_LIMIT")
            temporary = output.with_name(output.name + "." + sid + ".tmp")
            conn.execute("UPDATE exchange_collections SET next_revision=?,title=? WHERE collection_id=?", (revision + 1, title.strip(), collection_id))
            conn.execute("INSERT INTO exchange_exports VALUES(?,?,?,?,?,'Reserved',NULL,NULL,?)", (sid, collection_id, revision, str(output), str(temporary), _stamp()))
            conn.commit()
            checkpoint("reserved")
            gps_count = sum(record["original_gps"] is not None for record in records)
            summary = {"people": len(entities["people"]), "events": len(entities["events"]),
                       "gps": gps_count, "without_gps": len(records) - gps_count}
            progress({"phase": "capturing", "completed": 0, "total": len(records), "summary": summary})
            if large:
                with contextlib.suppress(sqlite3.Error, OSError):
                    cache = PortablePreviewCache(Path(db_path))
            identities = []
            inventory: list[dict] = []
            preview_bytes = preview_archive_bytes = preview_count = 0
            missing_previews: list[dict] = []
            manifest: dict[str, Any] = {}
            with (LargeCollectionWriter(temporary) if large else
                  zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_STORED, allowZip64=False)) as package:
                entity_bytes = b""
                if isinstance(package, LargeCollectionWriter):
                    _check_json(entities)
                    entity_bytes = _json(entities)
                    package.entities(entity_bytes)
                for i, (row, record) in enumerate(zip(rows, records), 1):
                    check_cancelled()
                    copied = temporary.with_suffix(".source") if portable and row["size"] <= SOURCE_BYTES else None
                    if large and shutil.disk_usage(output.parent).free < (row["size"] if copied else 0) + 16 * 1024 ** 2:
                        raise ExchangeError("Insufficient free space for the staged export", "E_STORAGE")
                    identity, preview = _capture_member(row, record, copied, quality, cancel, progress, cache,
                                                        metrics if large else None)
                    check_cancelled()
                    identities.append(identity)
                    if identity is None:
                        record["original"]["availability"] = "unavailable"
                    elif not portable:
                        record["original"]["availability"] = "available"
                    if identity and not portable:
                        digest, size = identity
                        record["original"]["content"] = {"sha256": digest, "bytes": size, "evidence": "fresh", "verified_at": _stamp()}
                    if large:
                        record["layout_decision"] = None
                        if identity:
                            record["extensions"]["sorta.verified_original"] = {"sha256": identity[0], "bytes": identity[1]}
                    if preview:
                        value, width, height = preview
                        name = f"previews/{record['record_id']}.jpg"
                        payload = _entry(name, value)
                        preview_count += 1
                        preview_bytes += len(value)
                        preview_archive_bytes += len(value) + 76 + 2 * len(name)
                        if not large and preview_archive_bytes + 22 > ARCHIVE_BYTES:
                            raise ExchangeError("Preview payload exceeds 64 MiB", "E_LIMIT")
                        record["preview"] = {"locator": {"type": "package_preview", "path": name},
                                             "sha256": payload["sha256"], "bytes": len(value), "media_type": "image/jpeg",
                                             "width": width, "height": height, "orientation": "upright"}
                        if isinstance(package, zipfile.ZipFile):
                            inventory.append(payload)
                            _write_member(package, name, value)
                    elif portable:
                        reason = "unavailable" if not identity else "decode" if copied else "source_limit"
                        missing_previews.append({"record_id": record["record_id"], "name": record["display_name"], "reason": reason})
                    if isinstance(package, LargeCollectionWriter):
                        _check_json(record)
                        package.record(_json(record), preview[0] if preview else b"")
                    progress({"phase": "previews" if portable else "hashing", "completed": i, "total": len(records), **metrics})
                checkpoint("hashed")
                if portable and not preview_count:
                    raise ExchangeError("No selected item could produce a preview", "E_NO_PREVIEWS")
                if isinstance(package, LargeCollectionWriter):
                    manifest_bytes = package.finish(collection_id=collection_id, snapshot_id=sid, revision=revision,
                                                    display_name=title.strip(), created_at=_stamp(),
                                                    record_count=len(records), entity_bytes=len(entity_bytes))
                else:
                    manifest_bytes, manifest = _finish_zip(package, records, entities, inventory, collection_id, sid,
                                                          revision, title, profile, portable, progress)
            progress({"phase": "validating"})
            if large:
                package_sha = _verify_large(temporary, manifest_bytes, check_cancelled)
            else:
                with temporary.open("r+b") as handle:
                    os.fsync(handle.fileno())
                    package_sha = hashlib.file_digest(handle, "sha256").hexdigest()
                _validate_zip(temporary, manifest_bytes, manifest)
            manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
            conn.execute("UPDATE exchange_exports SET state='Staged',manifest_sha256=?,package_sha256=? WHERE snapshot_id=?", (manifest_sha, package_sha, sid))
            conn.commit()
            checkpoint("staged")
            checkpoint("before_publish")
            for i, (r, identity) in enumerate(zip(records, identities)):
                if identity is not None:
                    try:
                        digest, size = _file_hash(Path(rows[i]["path"]), cancel, r["original"]["native_digest"], progress)
                    except OSError as exc:
                        raise ExchangeError("REFUSE_CHANGED_CONTENT", "REFUSE_CHANGED_CONTENT") from exc
                    if (digest, size) != identity:
                        raise ExchangeError("REFUSE_CHANGED_CONTENT", "REFUSE_CHANGED_CONTENT")
            conn.execute("BEGIN IMMEDIATE")
            selected_rows(conn, selected, set(cfg.vlm.exclude_classes) if cfg is not None else set(), selection_limit)
            if cancel.is_set():
                raise ExchangeError("CANCELLED", "CANCELLED")
            progress({"phase": "publishing"})
            if large:
                current_package_sha = _verify_large(temporary, manifest_bytes, check_cancelled)
            else:
                with temporary.open("rb") as staged_file:
                    current_package_sha = hashlib.file_digest(staged_file, "sha256").hexdigest()
            if current_package_sha != package_sha:
                raise ExchangeError("Staged package changed before publication", "E_INTEGRITY")
            if portable and not _destination_matches(output, prior_output, package_limit):
                raise ExchangeError("Portable output path was changed during export", "E_OUTPUT_EXISTS")
            os.replace(temporary, output)
            published = True
            checkpoint("published")
            conn.execute("UPDATE exchange_exports SET state='Published' WHERE snapshot_id=?", (sid,))
            conn.execute("UPDATE exchange_collections SET last_revision=? WHERE collection_id=?", (revision, collection_id))
            conn.commit()
            checkpoint("committed")
            result = {"collection_id": collection_id, "snapshot_id": sid, "revision": revision,
                      "output": str(output), "content_id": manifest_sha, "record_count": len(records)}
            if portable:
                result.update(preview_count=preview_count, preview_missing=len(missing_previews),
                              preview_bytes=preview_bytes, preview_issues=missing_previews, quality=quality,
                              archive_bytes=output.stat().st_size)
            if large:
                result.update(metrics, summary=summary)
            progress({"phase": "completed", "result": result})
            return result
        except BaseException as exc:
            conn.rollback()
            if published and isinstance(exc, Exception):
                result = {"collection_id": collection_id, "snapshot_id": sid, "revision": revision,
                          "output": str(output), "content_id": manifest_sha, "record_count": len(records),
                          "recovery_required": True}
                progress({"phase": "completed", "result": result, "code": "PUBLISHED_RECOVERY_REQUIRED"})
                return result
            if not published:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
                conn.execute("UPDATE exchange_exports SET state=? WHERE snapshot_id=?", ("Cancelled" if cancel.is_set() else "Failed", sid))
                conn.commit()
            if isinstance(exc, LargeCollectionLimit):
                raise ExchangeError(str(exc), "E_LIMIT") from exc
            raise
        finally:
            if cache is not None:
                cache.close()
            conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--collection-id")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--profile", choices=("references", "previews", "large"), default="references")
    parser.add_argument("--quality", choices=tuple(QUALITIES), default="balanced")
    args = parser.parse_args()
    cfg = None
    if args.config:
        from .config import load_config
        cfg = load_config(args.config)
    result = export_selection(args.db, json.loads(args.selected.read_text(encoding="utf-8")), args.output, args.title,
                              args.collection_id, cfg=cfg, profile=args.profile, quality=args.quality)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
