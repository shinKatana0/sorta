"""Build synthetic v1 schemas/packages/vectors only; never import applications."""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import struct
import warnings
import zipfile
import zlib
from pathlib import Path

VERSION = "1.0"
MAX_INT = 9007199254740991
COLLECTION = "10000000-0000-4000-8000-000000000001"
GENERATION = "20000000-0000-4000-8000-000000000001"
STAMP = "2026-01-01T00:00:00Z"
LIMITS = {"archive_bytes": 67108864, "total_bytes": 134217728,
          "member_bytes": 33554432, "manifest_bytes": 1048576,
          "entities_bytes": 8388608, "line_bytes": 65536, "records": 10000,
          "members": 10003, "entities": 20000, "preview_edge": 2048,
          "compression_ratio": 200, "json_depth": 32}


def encoded(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def obj(properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties,
            "required": list(properties) if required is None else required,
            "additionalProperties": False}


def nullable(value: dict) -> dict:
    return {"anyOf": [value, {"type": "null"}]}


def array(value: dict, maximum: int = 10000) -> dict:
    return {"type": "array", "items": value, "maxItems": maximum}


def schemas() -> dict[str, dict]:
    text = {"type": "string", "minLength": 1, "maxLength": 1024}
    ident = {"type": "string", "pattern": "^[A-Za-z0-9_-]{1,64}$"}
    uuid = {"type": "string", "pattern": "^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"}
    digest = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
    integer = {"type": "integer", "minimum": 0, "maximum": MAX_INT}
    stamp = {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$"}
    point = obj({"latitude": {"type": "number", "minimum": -90, "maximum": 90},
                 "longitude": {"type": "number", "minimum": -180, "maximum": 180}})
    provenance = obj({"index_generation": uuid, "row_id": text})
    locator = {"oneOf": [
        obj({"type": {"const": "windows_path"}, "value": {"type": "string", "minLength": 3, "maxLength": 4096}}),
        obj({"type": {"const": "android_content_uri"}, "value": {"type": "string", "pattern": "^content://[^\\s]+$", "maxLength": 4096}})]}
    place = obj({"country_code": nullable({"type": "string", "pattern": "^[A-Z]{2}$"}),
                 "region": nullable(text), "city": nullable(text), "geonames_id": nullable(integer)})
    capture = obj({"value": nullable({"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}(T[0-9]{2}:[0-9]{2}:[0-9]{2})?$"}),
                   "precision": {"enum": ["date", "second", "unknown"]},
                   "utc_offset_minutes": nullable({"type": "integer", "minimum": -840, "maximum": 840}),
                   "source": {"enum": ["exif", "filename", "mtime", "manual", "unknown"]},
                   "confidence": {"enum": ["high", "medium", "low", "unknown"]}})
    original = obj({"locator": nullable(locator),
                    "availability": {"enum": ["available", "unavailable", "unknown"]},
                    "indexed_bytes": nullable(integer),
                    "native_digest": nullable(obj({"algorithm": {"enum": ["sha256", "blake3"]},
                                                    "value": digest, "evidence": {"const": "indexed"}})),
                    "content": nullable(obj({"sha256": digest, "bytes": integer,
                                              "evidence": {"enum": ["fresh", "cached"]}, "verified_at": stamp}))})
    preview = obj({"locator": obj({"type": {"const": "package_preview"},
                                    "path": {"type": "string", "pattern": "^previews/[A-Za-z0-9_-]{1,64}\\.(png|jpg)$"}}),
                   "sha256": digest, "bytes": integer, "media_type": {"enum": ["image/png", "image/jpeg"]},
                   "width": {"type": "integer", "minimum": 1, "maximum": 2048},
                   "height": {"type": "integer", "minimum": 1, "maximum": 2048}, "orientation": {"const": "upright"}})
    media = obj({"record_id": ident, "kind": {"enum": ["photo", "raw", "video"]},
                 "display_name": text, "producer_ref": nullable(provenance), "original": original, "capture": capture,
                 "original_gps": nullable(obj({"point": point, "evidence": {"const": "current_file_metadata"}})),
                 "inferred_places": array(obj({"place": place, "method": {"enum": ["session", "trip", "path", "visual"]},
                                                 "confidence": {"enum": ["high", "medium", "low", "unknown"]}}), 32),
                 "manual_place": nullable(obj({"place": place, "assigned_at": nullable(stamp)})),
                 "layout_decision": nullable(obj({"action": {"enum": ["exclude", "reassign"]}, "target": nullable(text)})),
                 "derived": nullable(obj({"source": provenance, "operation": text,
                                           "inherited_fields": array(obj({"field": {"enum": ["capture", "gps", "people", "events", "classification"]},
                                                                          "source": provenance}), 5), "inherited_gps": nullable(point)})),
                 "people": array(ident, 256), "events": array(ident, 256),
                 "classifications": array(obj({"label": text, "source": {"enum": ["manual", "model", "heuristic"]},
                                                "confidence": nullable({"type": "number", "minimum": 0, "maximum": 1})}), 64),
                 "preview": nullable(preview), "extensions": {"type": "object"}})
    manifest = obj({"format": {"const": "sorta-geostack-exchange"},
                    "version": obj({"major": {"const": 1}, "minor": integer}),
                    "collection_id": uuid, "snapshot_id": uuid,
                    "revision": {"type": "integer", "minimum": 1, "maximum": MAX_INT},
                    "display_name": text, "producer": obj({"name": text, "version": text}),
                    "created_at": stamp, "profile": {"enum": ["references", "previews"]},
                    "required_capabilities": array(ident, 32), "optional_capabilities": array(ident, 32),
                    "record_count": {"type": "integer", "minimum": 1, "maximum": 10000},
                    "inventory": array(obj({"path": {"type": "string", "minLength": 1, "maxLength": 128},
                                             "bytes": integer, "sha256": digest}), 10002), "extensions": {"type": "object"}})
    entities = obj({"people": array(obj({"person_id": ident, "name": text}), 20000),
                    "events": array(obj({"event_id": ident, "name": text, "origin": {"enum": ["manual", "auto"]},
                                         "name_is_manual": {"type": "boolean"}, "started": capture, "ended": capture}), 20000)})
    return {f"{name}.schema.json": {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": f"urn:sorta-geostack:exchange:1:{name}", "title": f"Exchange {VERSION} {name}", **body}
    for name, body in [("manifest", manifest), ("media", media), ("entities", entities),
                       ("selection-token", obj({"index_generation": uuid, "row_incarnation": uuid,
                                                "row_version": {"type": "integer", "minimum": 1, "maximum": MAX_INT}}))]}


def png(red: int, gps: bool = False) -> bytes:
    def chunk(name: bytes, value: bytes) -> bytes:
        return struct.pack(">I", len(value)) + name + value + struct.pack(">I", zlib.crc32(name + value))
    # Two pixels: no faces, text, external media or decoder dependency.
    metadata = b""
    if gps:
        def entry(tag, kind, count, value):
            return struct.pack("<HHI", tag, kind, count) + (value if isinstance(value, bytes) else struct.pack("<I", value))
        # TIFF IFD0 -> GPS (0,0) and DateTimeOriginal, deliberately no offset tag.
        tiff = (b"II\x2a\x00\x08\x00\x00\x00" + struct.pack("<H", 2)
                + entry(0x8769, 4, 1, 140) + entry(0x8825, 4, 1, 38) + bytes(4)
                + struct.pack("<H", 4) + entry(1, 2, 2, b"N\x00\x00\x00")
                + entry(2, 5, 3, 92) + entry(3, 2, 2, b"E\x00\x00\x00") + entry(4, 5, 3, 116)
                + bytes(4) + struct.pack("<II", 0, 1) * 6
                + struct.pack("<H", 1) + entry(0x9003, 2, 20, 158) + bytes(4) + b"2026:01:02 03:04:05\x00")
        metadata = chunk(b"eXIf", tiff)
    pixels = bytes([0, red, 0, 0, 0, 0, 255])
    # One stored DEFLATE block: identical under zlib and zlib-ng, not their compressors.
    compressed = b"\x78\x01\x01" + struct.pack("<HH", len(pixels), len(pixels) ^ 0xffff) + pixels + struct.pack(">I", zlib.adler32(pixels))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 2, 0, 0, 0))
            + metadata + chunk(b"IDAT", compressed) + chunk(b"IEND", b""))


def record(record_id: str, data: bytes) -> dict:
    return {"record_id": record_id, "kind": "photo", "display_name": f"Synthetic {record_id}.png",
            "producer_ref": {"index_generation": GENERATION, "row_id": record_id},
            "original": {"locator": {"type": "windows_path", "value": f"C:\\GeoStackSynthetic\\{record_id}.png"},
                         "availability": "available", "indexed_bytes": len(data),
                         "native_digest": {"algorithm": "sha256", "value": sha(data), "evidence": "indexed"},
                         "content": {"sha256": sha(data), "bytes": len(data), "evidence": "fresh", "verified_at": STAMP}},
            "capture": {"value": None, "precision": "unknown", "utc_offset_minutes": None, "source": "unknown", "confidence": "unknown"},
            "original_gps": None, "inferred_places": [], "manual_place": None, "layout_decision": None,
            "derived": None, "people": [], "events": [], "classifications": [], "preview": None, "extensions": {}}


def snapshot(number: int) -> str:
    return f"30000000-0000-4000-8000-{number:012d}"


def package(records: list[dict], number: int = 1, revision: int = 1, collection: str = COLLECTION,
            entities: dict | None = None, previews: dict[str, bytes] | None = None) -> tuple[dict, dict[str, bytes]]:
    members = {"media.jsonl": b"".join(encoded(r) for r in records)}
    if entities is not None:
        members["entities.json"] = encoded(entities)
    members.update(previews or {})
    manifest = {"format": "sorta-geostack-exchange", "version": {"major": 1, "minor": 0},
                "collection_id": collection, "snapshot_id": snapshot(number), "revision": revision,
                "display_name": "Synthetic collection", "producer": {"name": "synthetic", "version": "1.0"},
                "created_at": STAMP, "profile": "previews" if previews else "references",
                "required_capabilities": ["previews"] if previews else [], "optional_capabilities": [],
                "record_count": len(records),
                "inventory": [{"path": p, "bytes": len(b), "sha256": sha(b)} for p, b in sorted(members.items())], "extensions": {}}
    return manifest, members


def zip_bytes(manifest: dict, members: dict[str, bytes], extra: list[tuple[str, bytes]] | None = None) -> bytes:
    output = io.BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as z:
        warnings.simplefilter("ignore", UserWarning)
        for name, value in [("manifest.json", encoded(manifest)), *sorted(members.items()), *(extra or [])]:
            info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, value)
    return output.getvalue()


def content_id(manifest_bytes: bytes) -> str:
    return sha(manifest_bytes)


def records_of(members: dict[str, bytes]) -> list[dict]:
    return [json.loads(line) for line in members["media.jsonl"].splitlines()]


def generate(destination: Path) -> list[str]:
    generated: list[str] = []

    def write(name: str, data: bytes) -> None:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        generated.append(name)

    for name, schema in schemas().items():
        write("schema/" + name, encoded(schema))
    write("limits.json", encoded(LIMITS))
    original, changed = png(255), png(128)
    write("corpus/originals/synthetic.png", original)
    write("corpus/originals/replaced.png", changed)
    write("corpus/originals/gps.png", png(255, gps=True))
    r = record("r1", png(255, gps=True))
    r["original_gps"] = {"point": {"latitude": 0, "longitude": 0}, "evidence": "current_file_metadata"}
    r["capture"] = {"value": "2026-01-02T03:04:05", "precision": "second", "utc_offset_minutes": None,
                    "source": "exif", "confidence": "high"}
    second = record("r2", original)
    second["inferred_places"] = [{"place": {"country_code": None, "region": None, "city": "Synthetic City", "geonames_id": None},
                                   "method": "session", "confidence": "low"}]
    second["manual_place"] = {"place": {"country_code": None, "region": "Synthetic Region", "city": None, "geonames_id": None},
                               "assigned_at": STAMP}
    second["layout_decision"] = {"action": "reassign", "target": "Synthetic destination"}
    missing = record("r3", original)
    missing["original"].update(availability="unavailable")
    missing["original"]["content"]["evidence"] = "cached"
    no_digest = record("r4", original)
    no_digest["original"].update(availability="unavailable", native_digest=None, content=None)
    derived = record("r5", changed)
    derived["derived"] = {"source": {"index_generation": GENERATION, "row_id": "unselected-source"},
                          "operation": "synthetic_restore", "inherited_fields": [{"field": "gps", "source": r["producer_ref"]}],
                          "inherited_gps": {"latitude": 0, "longitude": 0}}
    derived["capture"] = copy.deepcopy(r["capture"])
    derived["derived"]["inherited_fields"] = [{"field": field, "source": derived["derived"]["source"]} for field in ["gps", "capture"]]
    r["people"], r["events"] = ["p1"], ["e1", "e2"]
    r["classifications"] = [{"label": "synthetic_manual_label", "source": "manual", "confidence": None}]
    entity_data = {"people": [{"person_id": "p1", "name": "Synthetic Person"}],
                   "events": [{"event_id": e, "name": "Synthetic Event " + e, "origin": "manual", "name_is_manual": True,
                               "started": r["capture"], "ended": r["capture"]} for e in ["e1", "e2"]]}
    cases: list[dict] = []
    heads: dict[str, dict] = {}

    def add(name: str, pair: tuple[dict, dict[str, bytes]], expected: str = "VALID",
            extra: list[tuple[str, bytes]] | None = None) -> None:
        manifest, members = copy.deepcopy(pair)
        write("corpus/packages/" + name + ".zip", zip_bytes(manifest, members, extra))
        cases.append({"package": name + ".zip", "expected": expected})
        if expected == "VALID":
            heads[name] = {"collection_id": manifest["collection_id"], "snapshot_id": manifest["snapshot_id"],
                           "revision": manifest["revision"], "content_id": content_id(encoded(manifest)),
                           "members": [x["record_id"] for x in records_of(members)]}

    base = package([r, second, missing, no_digest, derived, record("r6", original)], entities=entity_data)
    add("references", base)
    native = record("native", original)
    # Golden BLAKE3 of these synthetic PNG bytes, measured with Sorta's installed blake3.
    # This evidence must never be substituted for the independent original SHA-256.
    native["original"]["native_digest"].update(algorithm="blake3", value="88a76a0171ca967449a0e383180996dbe281f4351751458368ec5284ff235313")
    add("native-blake3", package([native], 6, 1))
    add("update", package([record("new-record-id", original)], 2, 2))
    add("conflict", package([record("x", original)], 3, 1))
    add("same-snapshot-changed", package([record("x", changed)], 1, 1))
    add("same-snapshot-new-revision", package([record("x", original)], 1, 3))
    add("other-collection", package([record("r1", original)], 4, 1, "10000000-0000-4000-8000-000000000002"))
    preview_record = record("preview", original)
    preview_record["original"]["locator"] = {"type": "android_content_uri", "value": "content://synthetic.invalid/document/1"}
    preview_record["preview"] = {"locator": {"type": "package_preview", "path": "previews/preview.png"},
                                 "sha256": sha(original), "bytes": len(original), "media_type": "image/png",
                                 "width": 2, "height": 1, "orientation": "upright"}
    add("previews", package([preview_record], 5, 1, previews={"previews/preview.png": original}))
    future = copy.deepcopy(base)
    future[0]["version"]["minor"] = 7
    future[0]["optional_capabilities"] = ["future_optional"]
    future[0]["extensions"] = {"synthetic.future": {"value": "ignored"}}
    add("future-minor-optional", future)
    for name, change, expected in [
        ("unsupported-major", lambda m: m["version"].update(major=2), "E_VERSION"),
        ("required-capability", lambda m: m["required_capabilities"].append("future_required"), "E_CAPABILITY"),
        ("wrong-count", lambda m: m.update(record_count=7), "E_COUNT"),
        ("bad-checksum", lambda m: m["inventory"][0].update(sha256="0" * 64), "E_INTEGRITY"),
        ("declared-oversize", lambda m: m["inventory"][0].update(bytes=LIMITS["member_bytes"] + 1), "E_LIMIT")]:
        pair = copy.deepcopy(base)
        change(pair[0])
        add(name, pair, expected)
    bad = copy.deepcopy(r)
    bad["original_gps"]["point"]["latitude"] = 91
    add("invalid-coordinate", package([bad], entities=entity_data), "E_SCHEMA")
    bad = record("broken-ref", original)
    bad["people"] = ["unknown-person"]
    add("broken-entity", package([bad]), "E_REFERENCE")
    add("duplicate-record", package([record("r1", original)] * 2), "E_IDENTITY")
    bad = record("inherited-as-original", changed)
    bad["derived"], bad["original_gps"] = derived["derived"], r["original_gps"]
    add("inherited-as-original", package([bad]), "E_PROVENANCE")
    add("unsafe-path", base, "E_ARCHIVE_PATH", [("../escape.txt", b"synthetic")])
    add("absolute-path", base, "E_ARCHIVE_PATH", [("/escape.txt", b"synthetic")])
    add("duplicate-member", base, "E_ARCHIVE_DUPLICATE", [("media.jsonl", b"synthetic")])
    add("case-collision", base, "E_ARCHIVE_DUPLICATE", [("MEDIA.JSONL", b"synthetic")])
    add("unlisted-member", base, "E_INVENTORY", [("unlisted.txt", b"synthetic")])
    # One 1 MiB stored negative case is deterministic across zlib implementations.
    bomb = io.BytesIO()
    with zipfile.ZipFile(bomb, "w") as z:
        info = zipfile.ZipInfo("manifest.json", (2026, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_STORED
        z.writestr(info, b" " * (LIMITS["manifest_bytes"] + 1))
    write("corpus/packages/manifest-oversize.zip", bomb.getvalue())
    cases.append({"package": "manifest-oversize.zip", "expected": "E_LIMIT"})
    write("corpus/packages/truncated.zip", b"PK\x03\x04synthetic-truncated")
    cases.append({"package": "truncated.zip", "expected": "E_ZIP"})
    write("corpus/package-cases.json", encoded(cases))
    sequences = [
        {"name": "first-import", "initial": [], "incoming": "references", "expected": "ACCEPT_NEW"},
        {"name": "reimport", "initial": [heads["references"]], "incoming": "references", "expected": "NOOP"},
        {"name": "update", "initial": [heads["references"]], "incoming": "update", "expected": "ACCEPT_REPLACE"},
        {"name": "older", "initial": [heads["update"]], "incoming": "references", "expected": "REJECT_OLDER"},
        {"name": "conflict", "initial": [heads["references"]], "incoming": "conflict", "expected": "REJECT_REVISION_CONFLICT"},
        {"name": "snapshot-mutated", "initial": [heads["references"]], "incoming": "same-snapshot-changed", "expected": "REJECT_SNAPSHOT_CONFLICT"},
        {"name": "snapshot-reused", "initial": [heads["references"]], "incoming": "same-snapshot-new-revision", "expected": "REJECT_SNAPSHOT_CONFLICT"},
        {"name": "same-title-separate", "initial": [heads["references"]], "incoming": "other-collection", "expected": "ACCEPT_NEW"},
        {"name": "other-source-survives", "initial": [heads["references"], heads["other-collection"]], "incoming": "update", "expected": "ACCEPT_REPLACE"}]
    sequences.append({"name": "historical-snapshot-reused", "initial": [heads["update"]],
                      "seen_snapshots": [heads["references"]], "incoming": "same-snapshot-new-revision", "expected": "REJECT_SNAPSHOT_CONFLICT"})
    write("corpus/update-cases.json", encoded(sequences))
    write("corpus/heads.json", encoded(heads))
    generate_selection(write)
    write("corpus/interpretation.json", encoded({"max_integer": MAX_INT, "uuid": COLLECTION,
          "unknown": None, "unknown_capture": second["capture"], "ordinal_ids": ["A", "a"],
          "original_sha256": sha(original), "original_bytes": len(original), "preview_sha256": sha(original),
          "revision_one": 1, "windows_locator": r["original"]["locator"],
          "android_locator": preview_record["original"]["locator"], "preview_locator": preview_record["preview"]["locator"]}))
    write("corpus/original-cases.json", encoded([
        {"name": "matching-original", "expected_sha256": sha(original), "current_fixture": "synthetic.png", "expected": "VERIFIED"},
        {"name": "missing-with-digest", "expected_sha256": sha(original), "current_fixture": None, "expected": "UNAVAILABLE"},
        {"name": "missing-without-digest", "expected_sha256": None, "current_fixture": None, "expected": "UNAVAILABLE"},
        {"name": "no-sha256", "expected_sha256": None, "current_fixture": "synthetic.png", "expected": "UNVERIFIABLE"},
        {"name": "replaced-after-import-same-stat", "expected_sha256": sha(original), "current_fixture": "replaced.png", "expected": "CONTENT_MISMATCH"}]))
    write("corpus/removal-cases.json", encoded([{"name": "shared-content-remove-one", "initial": [heads["references"], heads["other-collection"]],
            "remove_collection_id": COLLECTION, "expected": [heads["other-collection"]], "originals_changed": False, "local_exclusions_changed": False}]))
    write("corpus/EXPECTED.md", ("# Synthetic corpus expected outcomes\n\nFormat validity is independent of update and selection decisions.\n\n| Package | Format result |\n|---|---|\n" +
          "".join(f"| `{c['package']}` | `{c['expected']}` |\n" for c in cases) +
          "\n| Sequence | Initial head(s) | Incoming | Decision |\n|---|---|---|---|\n" +
          "".join(f"| {c['name']} | {','.join(str(h['revision']) + ':' + h['snapshot_id'] for h in c['initial']) or 'empty'} | {c['incoming']}.zip | {c['expected']} |\n" for c in sequences) +
          "\nSelection, original-resolution and removal vectors contain their explicit initial inputs and expected outcomes in the adjacent JSON files.\n").encode("utf-8"))
    return sorted(generated)


def generate_selection(write) -> None:
    def token(incarnation="40000000-0000-4000-8000-000000000001", version=1, generation=GENERATION):
        return {"index_generation": generation, "row_incarnation": incarnation, "row_version": version}
    selected = [{"row_id": "1", "token": token()},
                {"row_id": "2", "token": token("40000000-0000-4000-8000-000000000002")}]
    current = [{**item, "eligible": True} for item in selected]
    cases = []
    for name, expected in [("unchanged", "READY"), ("index-reset", "REFUSE_STALE"),
                           ("reused-row-id", "REFUSE_STALE"), ("changed-record", "REFUSE_STALE"),
                           ("missing-row", "REFUSE_STALE"), ("forbidden-record", "REFUSE_FORBIDDEN"),
                           ("empty", "REFUSE_SELECTION"), ("duplicate", "REFUSE_SELECTION"),
                           ("mixed-read-snapshots", "REFUSE_READ_SNAPSHOT"), ("query-ranking-changed", "READY")]:
        request, rows, coherent = copy.deepcopy(selected), copy.deepcopy(current), True
        if name == "index-reset":
            for row in rows:
                row["token"]["index_generation"] = "20000000-0000-4000-8000-000000000002"
        elif name == "reused-row-id":
            rows[0]["token"]["row_incarnation"] = "40000000-0000-4000-8000-000000000003"
        elif name == "changed-record":
            rows[0]["token"]["row_version"] = 2
        elif name == "missing-row":
            rows.pop()
        elif name == "forbidden-record":
            rows[1]["eligible"] = False
        elif name == "empty":
            request = []
        elif name == "duplicate":
            request.append(request[0])
        elif name == "mixed-read-snapshots":
            coherent = False
        cases.append({"name": name, "selected": request, "current": rows, "coherent_read": coherent,
                      "ranking_now": ["9", "8"], "expected": expected,
                      "expected_rows": ["1", "2"] if expected == "READY" else []})
    write("corpus/selection-cases.json", encoded(cases))


def seal(root: Path) -> None:
    files = {p.relative_to(root).as_posix(): sha(p.read_bytes()) for p in sorted(root.rglob("*"))
             if p.is_file() and not any(x in p.parts for x in ("bin", "obj", "__pycache__"))
             and p.name != "SHA256SUMS.json"}
    (root / "SHA256SUMS.json").write_bytes(encoded({"bundle": "sorta-geostack-exchange", "version": VERSION, "files": files}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    generate(args.output)
    if args.seal:
        seal(args.output)
