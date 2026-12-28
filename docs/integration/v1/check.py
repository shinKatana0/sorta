"""Offline B1 conformance helper. Not an application importer or general schema SDK."""
from __future__ import annotations

import datetime as dt
import argparse
import json
import math
import re
import stat
import tempfile
import zipfile
from pathlib import Path

from generate import LIMITS, MAX_INT, content_id, generate, sha

ROOT = Path(__file__).resolve().parent
SUPPORTED = {"previews"}


class Invalid(ValueError):
    def __init__(self, code: str, location: str = "package"):
        super().__init__(f"{code}: {location}")
        self.code = code
        self.location = location


def require(condition: bool, code: str, location: str = "package") -> None:
    if not condition:
        raise Invalid(code, location)


def walk(value: object, depth: int = 0) -> None:
    require(depth <= LIMITS["json_depth"], "E_LIMIT", "JSON depth")
    if isinstance(value, str):
        require(len(value) <= 4096, "E_LIMIT", "string")
        require(not any(0xD800 <= ord(c) <= 0xDFFF for c in value), "E_JSON", "Unicode scalar")
        require(not any(ord(c) < 32 for c in value), "E_JSON", "control character")
    elif isinstance(value, float):
        require(math.isfinite(value), "E_JSON", "nonfinite")
    elif isinstance(value, dict):
        for key, child in value.items():
            walk(key, depth + 1)
            walk(child, depth + 1)
    elif isinstance(value, list):
        for child in value:
            walk(child, depth + 1)


def parse(data: bytes) -> object:
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "E_JSON", "duplicate key")
            result[key] = value
        return result
    try:
        result = json.loads(data.decode("utf-8"), object_pairs_hook=pairs,
                            parse_constant=lambda _: (_ for _ in ()).throw(Invalid("E_JSON", "constant")))
        walk(result)
        return result
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise Invalid("E_JSON") from exc


def schema_valid(schema: dict, value: object) -> bool:
    """Evaluate exactly the JSON Schema keywords used by our closed B1 schemas.

    No remote refs, plugins, format coercion or production validation dependency.
    Integer fields additionally enforce the protocol's integer-token restriction.
    """
    if "const" in schema and (type(value) is not type(schema["const"]) or value != schema["const"]):
        return False
    if "enum" in schema and not any(type(value) is type(v) and value == v for v in schema["enum"]):
        return False
    if "anyOf" in schema and not any(schema_valid(s, value) for s in schema["anyOf"]):
        return False
    if "oneOf" in schema and sum(schema_valid(s, value) for s in schema["oneOf"]) != 1:
        return False
    types = {"object": dict, "array": list, "string": str, "integer": int, "boolean": bool, "null": type(None)}
    kind = schema.get("type")
    if kind == "number":
        if type(value) not in (int, float) or not math.isfinite(value):
            return False
    elif kind and type(value) is not types[kind]:
        return False
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        if any(k not in value for k in schema.get("required", [])):
            return False
        if schema.get("additionalProperties") is False and any(k not in properties for k in value):
            return False
        if any(not schema_valid(properties[k], v) for k, v in value.items() if k in properties):
            return False
    if isinstance(value, list):
        if len(value) > schema.get("maxItems", MAX_INT):
            return False
        if "items" in schema and any(not schema_valid(schema["items"], v) for v in value):
            return False
    if isinstance(value, str):
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", MAX_INT):
            return False
        if "pattern" in schema and not re.search(schema["pattern"], value, flags=re.ASCII):
            return False
    if type(value) in (int, float):
        if not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf):
            return False
    return True


def check_schema_definition(schema: dict) -> None:
    allowed = {"$schema", "$id", "title", "type", "const", "enum", "anyOf", "oneOf", "properties",
               "required", "additionalProperties", "items", "maxItems", "minimum", "maximum", "minLength", "maxLength", "pattern"}
    require(not set(schema) - allowed, "E_SCHEMA", "unsupported test schema keyword")
    if "type" in schema:
        require(schema["type"] in {"object", "array", "string", "integer", "number", "boolean", "null"}, "E_SCHEMA")
    if "pattern" in schema:
        re.compile(schema["pattern"])
    for child in schema.get("properties", {}).values():
        check_schema_definition(child)
    for key in ("anyOf", "oneOf"):
        for child in schema.get(key, []):
            check_schema_definition(child)
    if "items" in schema:
        check_schema_definition(schema["items"])
    require(set(schema.get("required", [])) <= set(schema.get("properties", {})), "E_SCHEMA", "required properties")


def timestamp(value: str) -> None:
    try:
        dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise Invalid("E_METADATA", "timestamp") from exc


def capture(value: dict) -> None:
    if value["value"] is None:
        require(value["precision"] == "unknown" and value["utc_offset_minutes"] is None
                and value["source"] == value["confidence"] == "unknown", "E_METADATA", "unknown capture")
        return
    try:
        dt.datetime.strptime(value["value"], "%Y-%m-%dT%H:%M:%S" if value["precision"] == "second" else "%Y-%m-%d")
    except ValueError as exc:
        raise Invalid("E_METADATA", "capture") from exc
    require(value["precision"] in {"date", "second"} and value["source"] != "unknown", "E_METADATA", "capture source")
    if value["precision"] == "date":
        require(value["utc_offset_minutes"] is None, "E_METADATA", "date offset")


def package(path: Path) -> dict:
    require(path.stat().st_size <= LIMITS["archive_bytes"], "E_LIMIT", "archive")
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            require(len(infos) <= LIMITS["members"], "E_LIMIT", "members")
            names: set[str] = set()
            total = 0
            for info in infos:
                name = info.filename
                require(bool(re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", name))
                        and all(x not in {".", ".."} for x in name.split("/")) and len(name) <= 128,
                        "E_ARCHIVE_PATH", name)
                require(name.lower() not in names, "E_ARCHIVE_DUPLICATE", name)
                names.add(name.lower())
                mode = info.external_attr >> 16
                require(not info.flag_bits & 1 and info.compress_type in {0, 8}
                        and info.extract_version < 45 and stat.S_IFMT(mode) in {0, stat.S_IFREG}
                        and not mode & 0o111, "E_ZIP", name)
                limit = LIMITS["manifest_bytes"] if name == "manifest.json" else LIMITS["entities_bytes"] if name == "entities.json" else LIMITS["member_bytes"]
                require(info.file_size <= limit and info.file_size <= max(1, info.compress_size) * LIMITS["compression_ratio"], "E_LIMIT", name)
                total += info.file_size
            require(total <= LIMITS["total_bytes"], "E_LIMIT", "total")
            require("manifest.json" in archive.namelist() and "media.jsonl" in archive.namelist(), "E_INVENTORY")
            # Bounded reads; no extraction, locator dereference, decode or application DB access.
            members = {i.filename: archive.read(i) for i in infos}
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError) as exc:
        raise Invalid("E_ZIP") from exc
    m = parse(members["manifest.json"])
    require(isinstance(m, dict), "E_SCHEMA", "manifest")
    require(isinstance(m.get("version"), dict) and type(m["version"].get("major")) is int
            and m["version"]["major"] == 1, "E_VERSION")
    require(schema_valid(parse((ROOT / "schema/manifest.schema.json").read_bytes()), m), "E_SCHEMA", "manifest")
    timestamp(m["created_at"])
    require(set(m["required_capabilities"]) <= SUPPORTED, "E_CAPABILITY")
    require(len(set(m["required_capabilities"])) == len(m["required_capabilities"])
            and len(set(m["optional_capabilities"])) == len(m["optional_capabilities"])
            and not set(m["required_capabilities"]) & set(m["optional_capabilities"]), "E_CAPABILITY")
    inventory = m["inventory"]
    require(all(i["bytes"] <= LIMITS["member_bytes"] for i in inventory), "E_LIMIT", "declared member")
    require([i["path"] for i in inventory] == sorted(set(i["path"] for i in inventory))
            and {i["path"] for i in inventory} == set(members) - {"manifest.json"}, "E_INVENTORY")
    for i in inventory:
        require(i["path"] in {"media.jsonl", "entities.json"} or re.fullmatch(r"previews/[A-Za-z0-9_-]{1,64}\.(png|jpg)", i["path"]), "E_INVENTORY")
        data = members[i["path"]]
        require(i["bytes"] == len(data) and i["sha256"] == sha(data), "E_INTEGRITY", i["path"])
    data = members["media.jsonl"]
    require(data.endswith(b"\n") and b"\r" not in data, "E_JSON", "JSONL newline")
    lines = data.splitlines()
    require(len(lines) <= LIMITS["records"] and all(len(x) <= LIMITS["line_bytes"] for x in lines), "E_LIMIT", "JSONL")
    records = [parse(line) for line in lines]
    require(len(records) == m["record_count"], "E_COUNT")
    media_schema = parse((ROOT / "schema/media.schema.json").read_bytes())
    require(all(schema_valid(media_schema, r) for r in records), "E_SCHEMA", "media")
    ids = [r["record_id"] for r in records]
    require(len(set(ids)) == len(ids), "E_IDENTITY", "record IDs")
    entities = parse(members["entities.json"]) if "entities.json" in members else {"people": [], "events": []}
    require(schema_valid(parse((ROOT / "schema/entities.schema.json").read_bytes()), entities), "E_SCHEMA", "entities")
    require(sum(len(entities[k]) for k in ("people", "events")) <= LIMITS["entities"], "E_LIMIT", "entities")
    people, events = [p["person_id"] for p in entities["people"]], [e["event_id"] for e in entities["events"]]
    require(len(set(people)) == len(people) and len(set(events)) == len(events), "E_IDENTITY", "entity IDs")
    for event in entities["events"]:
        capture(event["started"])
        capture(event["ended"])
    used_people: set[str] = set()
    used_events: set[str] = set()
    used_previews: set[str] = set()
    for r in records:
        capture(r["capture"])
        o = r["original"]
        if o["locator"] and o["locator"]["type"] == "windows_path":
            value = o["locator"]["value"]
            require(bool(re.fullmatch(r"[A-Za-z]:\\(?:[^<>:\"/|?*\x00-\x1f\\]+\\)*[^<>:\"/|?*\x00-\x1f\\]+", value)), "E_LOCATOR")
            reserved = {"CON", "PRN", "AUX", "NUL"} | {f"{p}{n}" for p in ("COM", "LPT") for n in range(1, 10)}
            require(all(c not in {".", ".."} and not c.endswith((".", " ")) and c.split(".")[0].upper() not in reserved
                        for c in value[3:].split("\\")), "E_LOCATOR")
        if o["content"]:
            timestamp(o["content"]["verified_at"])
            require(o["content"]["evidence"] != "fresh" or o["availability"] == "available", "E_METADATA", "fresh availability")
        require(o["availability"] != "available" or o["locator"] is not None, "E_LOCATOR")
        for key, known, used in [("people", people, used_people), ("events", events, used_events)]:
            require(len(set(r[key])) == len(r[key]) and set(r[key]) <= set(known), "E_REFERENCE", key)
            used.update(r[key])
        d = r["derived"]
        if d:
            fields = [i["field"] for i in d["inherited_fields"]]
            require(len(fields) == len(set(fields)), "E_PROVENANCE")
            require(d["inherited_gps"] is None or "gps" in fields, "E_PROVENANCE")
            require("gps" not in fields or r["original_gps"] is None, "E_PROVENANCE", "inherited GPS")
        if r["manual_place"] and r["manual_place"]["assigned_at"]:
            timestamp(r["manual_place"]["assigned_at"])
        if r["layout_decision"]:
            decision = r["layout_decision"]
            require((decision["action"] == "exclude") == (decision["target"] is None), "E_METADATA", "layout")
        if r["preview"]:
            p = r["preview"]
            name = p["locator"]["path"]
            require(name not in used_previews and name in members, "E_REFERENCE", "preview")
            used_previews.add(name)
            require(p["bytes"] == len(members[name]) and p["sha256"] == sha(members[name]), "E_INTEGRITY", name)
            require(name.endswith(".png") == (p["media_type"] == "image/png"), "E_METADATA", "preview type")
    require(set(people) == used_people and set(events) == used_events, "E_REFERENCE", "unrelated entities")
    require(used_previews == {n for n in members if n.startswith("previews/")}, "E_REFERENCE", "unrelated previews")
    require((m["profile"] == "previews") == bool(used_previews)
            and ("previews" in m["required_capabilities"]) == bool(used_previews), "E_CAPABILITY", "preview profile")
    return {"collection_id": m["collection_id"], "snapshot_id": m["snapshot_id"], "revision": m["revision"],
            "content_id": content_id(members["manifest.json"]), "members": ids}


def update(initial: list[dict], incoming: dict, seen_snapshots: list[dict] | None = None) -> str:
    for old in initial + (seen_snapshots or []):
        if old["snapshot_id"] == incoming["snapshot_id"] and any(old[k] != incoming[k] for k in ("collection_id", "revision", "content_id")):
            return "REJECT_SNAPSHOT_CONFLICT"
    old = next((h for h in initial if h["collection_id"] == incoming["collection_id"]), None)
    if old is None:
        return "ACCEPT_NEW"
    if incoming["revision"] < old["revision"]:
        return "REJECT_OLDER"
    if old["snapshot_id"] == incoming["snapshot_id"]:
        return "NOOP"
    if old["revision"] == incoming["revision"]:
        return "REJECT_REVISION_CONFLICT"
    return "ACCEPT_REPLACE"


def selection(case: dict) -> tuple[str, list[str]]:
    selected = case["selected"]
    if not selected or len({r["row_id"] for r in selected}) != len(selected):
        return "REFUSE_SELECTION", []
    if not case["coherent_read"]:
        return "REFUSE_READ_SNAPSHOT", []
    current = {r["row_id"]: r for r in case["current"]}
    if any(r["row_id"] not in current or r["token"] != current[r["row_id"]]["token"] for r in selected):
        return "REFUSE_STALE", []
    if any(not current[r["row_id"]]["eligible"] for r in selected):
        return "REFUSE_FORBIDDEN", []
    return "READY", [r["row_id"] for r in selected]


def original_decision(expected: str | None, data: bytes | None) -> str:
    if data is None:
        return "UNAVAILABLE"
    if expected is None:
        return "UNVERIFIABLE"
    return "VERIFIED" if sha(data) == expected else "CONTENT_MISMATCH"


def main() -> None:
    manifest = parse((ROOT / "SHA256SUMS.json").read_bytes())
    actual_files = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()
                    and not any(x in p.parts for x in ("bin", "obj", "__pycache__")) and p.name != "SHA256SUMS.json"}
    require(actual_files == set(manifest["files"]), "E_INTEGRITY", "bundle inventory")
    for name, expected in manifest["files"].items():
        require(sha((ROOT / name).read_bytes()) == expected, "E_INTEGRITY", name)
    for path in (ROOT / "schema").glob("*.json"):
        check_schema_definition(parse(path.read_bytes()))
    # Regeneration lives under this checkout's .local, never in an archive/profile.
    scratch = ROOT.parents[2] / ".local/exchange-v1"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        target = Path(temp)
        for name in generate(target):
            require((target / name).read_bytes() == (ROOT / name).read_bytes(), "E_INTEGRITY", "regeneration " + name)
    heads = {}
    cases = parse((ROOT / "corpus/package-cases.json").read_bytes())
    for case in cases:
        result = "VALID"
        try:
            head = package(ROOT / "corpus/packages" / case["package"])
            heads[Path(case["package"]).stem] = head
        except Invalid as exc:
            result = exc.code
        require(result == case["expected"], "E_EXPECTED", f"{case['package']}: {result} != {case['expected']}")
    require(heads == parse((ROOT / "corpus/heads.json").read_bytes()), "E_EXPECTED", "heads")
    sequences = parse((ROOT / "corpus/update-cases.json").read_bytes())
    for case in sequences:
        incoming = heads[case["incoming"]]
        decision = update(case["initial"], incoming, case.get("seen_snapshots"))
        require(decision == case["expected"], "E_EXPECTED", case["name"])
        if decision == "ACCEPT_REPLACE":
            after = [h for h in case["initial"] if h["collection_id"] != incoming["collection_id"]] + [incoming]
            require(len(after) == len(case["initial"]), "E_EXPECTED", "other collection membership")
    selections = parse((ROOT / "corpus/selection-cases.json").read_bytes())
    for case in selections:
        token_schema = parse((ROOT / "schema/selection-token.schema.json").read_bytes())
        require(all(schema_valid(token_schema, r["token"]) for r in case["selected"] + case["current"]), "E_SCHEMA", "token vectors")
        require(selection(case) == (case["expected"], case["expected_rows"]), "E_EXPECTED", case["name"])
    originals = parse((ROOT / "corpus/original-cases.json").read_bytes())
    for case in originals:
        data = (ROOT / "corpus/originals" / case["current_fixture"]).read_bytes() if case["current_fixture"] else None
        require(original_decision(case["expected_sha256"], data) == case["expected"], "E_EXPECTED", case["name"])
    for case in parse((ROOT / "corpus/removal-cases.json").read_bytes()):
        after = [h for h in case["initial"] if h["collection_id"] != case["remove_collection_id"]]
        require(after == case["expected"] and not case["originals_changed"] and not case["local_exclusions_changed"], "E_EXPECTED", case["name"])
    print(f"PASS: {len(cases)} packages, {len(sequences)} update decisions, {len(selections)} selection preconditions, {len(originals)} original-resolution and 1 removal vectors; schemas, integrity, deterministic regeneration.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path)
    args = parser.parse_args()
    if args.package:
        try:
            print(json.dumps({"status": "VALID", "head": package(args.package)}))
        except Invalid as error:
            print(json.dumps({"status": "INVALID", "code": error.code, "location": error.location}))
            raise SystemExit(1) from None
    else:
        main()
