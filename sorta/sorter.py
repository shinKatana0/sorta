"""F5: sorting by moving files.

Contract: reads files/places/manual_places/faces/face_clusters/events/event_files/
media_class/manual_overrides, writes to move_batches/moves and to the FS. The only exception:
after a successful move, files.path is updated so the index stays valid; undo
restores the old value.

Invariants (must not be broken):
  - without apply=True, no FS operation except writing the CSV plan next to the DB;
  - a moves row (status='planned') is committed BEFORE the file is moved; after
    the move and verification (dst exists, size matches) — 'done';
  - an existing dst is never overwritten: suffixes _1, _2, ...;
  - cross-device (os.rename -> OSError): copy -> blake3 verify -> delete src;
    on a hash mismatch the copy is deleted, move.status='failed', the process
    continues;
  - undo: reverse journal order, dst -> src, status='undone'; a missing dst is
    logged, the rollback continues.
  - F236: every directory level the sort creates is journaled BEFORE the mkdir, and undo
    removes the journaled ones that are empty — never a directory it did not make.
  - copy mode (C16, --copy): src is NOT deleted and files.path does NOT change;
    move_batches.operation='copy' lets undo distinguish it (deletes dst instead of dst -> src).

What a person decided outranks what the program inferred:

F77 (manual_overrides, written by the web app). action='exclude' — the file leaves the
plan and stays where it lies, counted apart from the --exclude directories.
action='reassign' — the chosen folder wins over the dedup choice, the junk verdict,
not_personal and geo. F203: the target is a NAME and not a choice from a list, so it may
name a folder the plan does not contain; it arrives from the DB, so it is validated
against the sort root (`_manual_target_parts`) and an invalid one is ignored with a
warning. F103 adds action='photo': the junk/document/product verdict is neutralised for
ROUTING only, so re-running the junk tier cannot wipe the correction.

F85c (manual_places): a place assigned to a whole event or a whole source folder. Read
here and NOT in geo, because `places` has a single writer and is recomputed from scratch
on every geo run. It replaces the automatic place as a WHOLE (country, city and district
together, never a mix) and reports place_confidence='manual'. Everything above it in
_target_parts still outranks it — those are decisions about what the file IS, while an
assignment only says where it was taken. One limit: `--where country=/city=` still
selects on the AUTOMATIC place, being a SQL filter over `places` applied before the
manual row replaces anything.

Where an undated or placeless file goes is decided in `_target_parts` and in the three
helpers above it, each with its own measurements: low_date vs downloaded (F78), the meme
that cannot be judged (F83), and the country/region levels below a city (F86, F202).
"""
from __future__ import annotations

import csv
import json
import logging
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from os import link as _publish_link
from os import rename as _publish_rename
import sqlite3
import stat
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Callable, Iterator, Sequence
from urllib.parse import quote

from . import i18n, imaging
from .config import Config, FeaturesConfig
from .dedup import near_duplicate_groups
from .detect import ANIMAL_LABELS, DetectorSettings, detector_settings
from .faults import Fault
from .geodata import GeoResolver
from .hashing import file_hash
from .indexer import excludes_path, load_excludes
# F137: the one constant of the read rule that belongs to the stage that writes it —
# spelling 'real' a second time here is how the two halves start meaning different things.
from .junk import PET_VLM_REAL
from .search import TextEncoder, search_text

_log = logging.getLogger(__name__)


def _report_dir(cfg: Config) -> Path:
    """Directory for sort plan reports (CSV/HTML/thumbs): `cfg.sort.report_dir`, else
    `report_output/` next to the DB (F56) — one gitignored place for reports that carry
    real place names and paths. Created on access."""
    d = getattr(cfg.sort, "report_dir", None)
    base = Path(d) if d else Path(cfg.database).resolve().parent / "report_output"
    base.mkdir(parents=True, exist_ok=True)
    return base


MODES = ("city", "person", "event")
_MULTI_PERSON = ("primary", "shared_folder")

_CSV_COLUMNS = [
    "path", "taken_at", "taken_at_confidence", "country", "city",
    "place_confidence", "persons", "event", "junk_verdict", "junk_source",
    "target", "reason",
]

# The root of the merged_into chain for each cluster (the effective cluster, like
# faces.resolve_root but in SQL) + people labels on files. Clusters that cannot be
# reached from a root (a broken cyclic chain) do not enter _roots and are simply
# ignored. casefold() — a UDF, see _sql_casefold: a case-insensitive comparison that
# works for Cyrillic too (SQLite NOCASE is ASCII-only).
_CTE = """WITH RECURSIVE _roots(id, root) AS (
    SELECT id, id FROM face_clusters WHERE merged_into IS NULL
    UNION ALL
    SELECT fc.id, r.root FROM face_clusters fc JOIN _roots r ON fc.merged_into = r.id
), _person_files(file_id, label, bbox) AS (
    SELECT fa.file_id, cl.label, fa.bbox
    FROM faces fa
    JOIN _roots r ON fa.cluster_id = r.id
    JOIN face_clusters cl ON cl.id = r.root
    WHERE cl.label IS NOT NULL AND fa.bbox != '[]'
)
"""

def _layout_excluded_dirs(cfg: Config) -> list[Path]:
    """F82: the `skip_layout` section of the exclusion file, as absolute directories.

    Entries there are relative to a source root, so they are resolved against every
    source. Read only — the file belongs to the indexer and the web app.
    """
    excludes = load_excludes(excludes_path(cfg))
    dirs: list[Path] = []
    for src in cfg.sources:
        root = Path(src).expanduser().resolve()
        for rel in sorted(excludes.layout_for_root(src)):
            dirs.append(root.joinpath(*rel.split("/")))
    return dirs


def _resolve_excludes(cfg: Config, exclude: Sequence[str] | None) -> list[Path]:
    """--exclude (repeatable) + config sort.exclude_dirs + the `skip_layout` folders
    ticked in the web app (F82), COMBINED: the tree in the UI adds to what config.yaml
    and the command line say. Absolute and resolved, for comparison by directory
    boundary (see _is_excluded)."""
    dirs = list(exclude or [])
    dirs += list(cfg.sort.exclude_dirs)
    return [Path(d).resolve() for d in dirs] + _layout_excluded_dirs(cfg)


def _is_excluded(path: Path, excludes: list[Path]) -> bool:
    """True if path is inside any of excludes (including excludes itself).

    `Path.is_relative_to` compares parts through the platform flavour, so on Windows it
    is already case-insensitive (ntpath casefold) and needs no normalisation here.
    """
    return any(path.is_relative_to(ex) for ex in excludes)


_WHERE_FIELDS = ("city", "country", "event", "person", "year")
_YEAR_OPS = ("=", "!=", ">=", "<=", ">", "<")
_EXPR_RE = re.compile(r"^\s*([A-Za-z_]+)\s*(>=|<=|!=|=|>|<)\s*(.+?)\s*$")
_STR_CONDS = {
    "country": "casefold(p.country) = casefold(?)",
    "city": "casefold(p.city) = casefold(?)",
    "person": ("f.id IN (SELECT file_id FROM _person_files "
               "WHERE casefold(label) = casefold(?))"),
    "event": ("f.id IN (SELECT ef.file_id FROM event_files ef "
              "JOIN events e ON e.id = ef.event_id "
              "WHERE casefold(e.name) = casefold(?))"),
}


def _sql_casefold(s: str | None) -> str | None:
    return s.casefold() if isinstance(s, str) else s


def parse_where(exprs: Sequence[str], lang: i18n.Lang = "en",
                resolver: GeoResolver | None = None) -> tuple[str, list[str | int]]:
    """Parse --where conditions into a SQL condition (joined by AND) + parameters.

    The condition assumes the aliases f (files), p (places) and the CTE _person_files,
    which the query in plan_and_sort injects. String fields compare case-insensitively
    (the casefold UDF); year takes every operator.

    F46: country/city given in the config language are resolved through `resolver` into a
    canonical ISO cc / list of geonameid, so folders named «Россия»/«Москва» and a
    --where in the same language stay in sync. Without a resolver, or when nothing
    resolves, it falls back to the string comparison (country=RU/city=Moscow still work).
    A city with several geonameid matches any of them.
    """
    conds: list[str] = []
    params: list[str | int] = []
    for expr in exprs:
        m = _EXPR_RE.match(expr)
        if not m:
            raise ValueError(
                f"--where: condition {expr!r} not parsed; the format is "
                f"<field><op><value>, fields: {', '.join(_WHERE_FIELDS)}")
        fld, op, value = m.group(1).lower(), m.group(2), m.group(3)
        if fld == "year":
            try:
                params.append(int(value))
            except ValueError:
                raise ValueError(f"--where: year is compared with an integer, "
                                 f"got {value!r}") from None
            conds.append(f"CAST(substr(f.taken_at, 1, 4) AS INTEGER) {op} ?")
        elif fld in _STR_CONDS:
            if op != "=":
                raise ValueError(
                    f"--where: field {fld} allows the operator '=' only; "
                    f"the operators {' '.join(_YEAR_OPS)} are for year alone")
            if fld == "country":
                cc = resolver.country_cc_by_name(value, lang) if resolver else None
                conds.append(_STR_CONDS["country"])
                params.append(cc if cc else value)
            elif fld == "city":
                ids = resolver.city_ids_by_name(value, lang) if resolver else []
                if ids:
                    # OR with a string match: does not lose files where
                    # city_geonameid is not set (online G2b — only the text
                    # p.city from Nominatim), even if value resolves in the
                    # bundled data.
                    qmarks = ",".join("?" * len(ids))
                    conds.append(f"(p.city_geonameid IN ({qmarks}) OR "
                                 f"{_STR_CONDS['city']})")
                    params.extend(ids)
                    params.append(value)
                else:
                    conds.append(_STR_CONDS["city"])
                    params.append(value)
            else:
                conds.append(_STR_CONDS[fld])
                params.append(value)
        else:
            raise ValueError(f"--where: unknown field {fld!r}; "
                             f"allowed are: {', '.join(_WHERE_FIELDS)}")
    return (" AND ".join(conds) if conds else "1"), params


# --- Layout ------------------------------------------------------------------

_FORBIDDEN_CHARS = set('<>:"/\\|?*')
_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL",
                   *(f"COM{i}" for i in range(1, 10)),
                   *(f"LPT{i}" for i in range(1, 10))}


def _sanitize(name: str) -> str:
    """A directory name safe for Windows/NTFS."""
    s = "".join("_" if c in _FORBIDDEN_CHARS or ord(c) < 32 else c for c in name)
    s = s.strip().rstrip(" .")
    if not s:
        return "_"
    if s.split(".")[0].upper() in _RESERVED_NAMES:
        return "_" + s
    return s


# F203: why a reassign target is refused, as CODES and not sentences — the web app says
# the reason in the interface language, so the catalog holds the wording and the server
# sends the word (the `_ALBUM_BLOCKED_*` arrangement of F193). Four codes because the
# four mistakes are different and want different sentences.
TARGET_EMPTY = "empty"                # nothing to name a folder with
TARGET_NOT_RELATIVE = "not_relative"  # a backslash, a colon or a leading «/»
TARGET_PARENT = "parent"              # a «..» segment — a climb out of the sort root
TARGET_CONTROL = "control"            # a control character inside the name


def manual_target_parts(target: object) -> tuple[list[str] | None, str | None]:
    """The layout segments a reassign target names — or the reason it is no name at all.

    Returns `(parts, None)` or `(None, reason)`, one of the `TARGET_*` codes above.
    Accepted: a relative POSIX path of plain segments. Refused: an empty value, a
    backslash or a colon (`..\\..\\x`, `C:/win`, UNC), a leading `/`, a `..` segment, a
    control character. What survives goes through `_sanitize` — the web app asks this
    same function, so a second cleaning rule cannot drift away from it.

    The other forbidden characters (`<>"|?*`) are NOT a refusal: `_sanitize` underscores
    them for a city name too, and a target is held to the layout's rules, not stricter.
    """
    if not isinstance(target, str) or not target.strip():
        return None, TARGET_EMPTY
    raw = target.strip()
    if any(ord(ch) < 32 for ch in raw):
        # `_sanitize` would turn these into underscores, which is the wrong answer here:
        # nobody types a control character, so it arrived by an invisible paste.
        return None, TARGET_CONTROL
    if "\\" in raw or ":" in raw or raw.startswith("/"):
        return None, TARGET_NOT_RELATIVE
    if ".." in [seg.strip() for seg in raw.split("/")]:
        return None, TARGET_PARENT
    parts = [_sanitize(seg) for seg in raw.split("/") if seg.strip() not in ("", ".")]
    if not parts:
        return None, TARGET_EMPTY
    return parts, None


def _manual_target_parts(target: str | None, src: str) -> list[str] | None:
    """F77: `manual_overrides.target` -> layout segments under the sort root, or None.

    The one input of this feature that becomes a WRITE path, so it is asked of
    `manual_target_parts` again HERE, where the destination is built. The web app
    refusing it (F203) does not make this redundant: the table is a file on disk, and a
    row that arrived by another route still must not write outside the root.
    """
    parts, refusal = manual_target_parts(target)
    if parts is not None:
        return parts
    if refusal == TARGET_EMPTY:
        _log.warning("sort: manual override ignored — empty target: %r (%s)",
                     target, src)
    else:
        _log.warning("sort: manual override ignored — the target leaves the layout root "
                     "or is not a relative path: %r (%s)", target, src)
    return None


def _looks_like_a_camera_shot(row: sqlite3.Row) -> bool:
    """F78: does the file carry ANY trace of having been shot by a camera?

    One of camera_make / camera_model / gps_lat is enough — messengers strip most of the
    EXIF from a forwarded photo, and demanding several signals would push real shots into
    the downloaded folder. gps_lat is compared to None on purpose: 0.0 is a valid
    latitude (the Null Island guard in geo.py), so a truthiness test would drop it.
    """
    return bool(row["camera_make"] or row["camera_model"]
                or row["gps_lat"] is not None)


def _is_indistinguishable_meme(row: sqlite3.Row) -> bool:
    """F83: a `meme` verdict on a file that carries nothing to judge it by.

    Measured on the live collection: 3437 files have no camera trace at all (camera_make,
    camera_model and gps_lat all NULL), and for those CLIP decides `photo` vs `meme` on
    content alone and is wrong in BOTH directions. This is NOT an accuracy improvement —
    there is nothing left in the file to tell the two apart, and the rule only replaces
    two coin flips with one predictable outcome; the fix for them is a correction by eye
    (F77). Only `meme` collapses: `document` and `screenshot` are the categories a person
    opens by hand, and a scanner writes no camera EXIF either. Among 20743 camera shots
    there were 0 false `meme`, so files with a trace are untouched.
    """
    return row["junk_verdict"] == "meme" and not _looks_like_a_camera_shot(row)


def _undated_parts(row: sqlite3.Row, lang: i18n.Lang) -> tuple[list[str], str]:
    """F78: the target for a file whose year could not be determined. A real shot with an
    unread date keeps _Unsorted/low_date/; anything without a camera trace goes to
    _Unsorted/downloaded/ under its own reason, so the report tells the two apart."""
    if _looks_like_a_camera_shot(row):
        return [i18n.folder("unsorted", lang), i18n.folder("low_date", lang)], "low_date"
    return [i18n.folder("unsorted", lang), i18n.folder("downloaded", lang)], "downloaded"


def _city_display_name(city: str | None, city_gid: int | None,
                       lang: i18n.Lang, resolver: GeoResolver) -> str | None:
    """G3: the city name to lay out and to show, in `lang`.

    `places` holds the English anchor plus `city_geonameid`, so the translation happens
    HERE, once per row: switching the folder language changes every city name with no geo
    query and no write into `places`. Without a geonameid the DB text is the only name
    there is (a landmark, an online provider's answer, a hand-assigned place). And
    `GeoResolver.name` ends its fallback chain with the geonameid itself — a folder
    called `498817` explains nothing, so the anchor is used instead.
    """
    if city_gid is None:
        return city
    name = resolver.name(city_gid, lang)
    if name == str(city_gid) and city:
        return city
    return name


def _region_display_name(region_gid: int | None, lang: i18n.Lang,
                         resolver: GeoResolver) -> str | None:
    """F202: the name of a hand-assigned admin1 region, in `lang`; None — no region.

    Stored as a geonameid alone (`manual_places.region_geonameid`), so there is no anchor
    text to fall back on: an unknown id resolves to the number itself, and the caller
    lays the file out one level up instead — the refusal `_city_display_name` makes.
    """
    if region_gid is None:
        return None
    name = resolver.name(region_gid, lang)
    return None if name == str(region_gid) else name


def _year_of(taken_at: str | None, confidence: str | None) -> str | None:
    if not taken_at or len(taken_at) < 4 or not taken_at[:4].isdigit():
        return None
    if confidence == "low":
        return None
    return taken_at[:4]


def _target_parts(mode: str, strategy: str, row: sqlite3.Row,
                  persons: list[tuple[str, float]],
                  event: tuple[str, str | None] | None,
                  lang: i18n.Lang, resolver: GeoResolver,
                  drop_unlocalized_district: bool = True) -> tuple[list[str], str]:
    """The relative target directory (a list of segments) + a reason for the CSV.

    Service folders and countries are localized through i18n.folder/i18n.country (F27);
    the reason is a stable English code. City and district go through the resolver when
    a geonameid is known and stay as the DB text otherwise — and neither name may end up
    being the geonameid itself (see _city_display_name).
    """
    if row["manual_action"] == "reassign":
        # F77: dragged into a folder by hand, which outranks EVERY rule below — they
        # looked at the frame, the classifier did not. An invalid target falls through.
        manual_parts = _manual_target_parts(row["manual_target"], row["path"])
        if manual_parts is not None:
            return manual_parts, "manual_reassign"
    if row["dedup_action"] == "to_delete":
        # U3b: an explicit decision from the web app — above city/junk/document/
        # not_personal, into «_удалить» whatever the sort mode is.
        return [i18n.folder("to_delete", lang)], "dedup_delete"
    if row["not_personal"]:
        # F17: a downloaded movie/series (release name, marked at indexing) — not
        # personal media, past the city/date/people layout, into a separate folder.
        return [i18n.folder("unsorted", lang), i18n.folder("not_personal", lang)], "not_personal"
    verdict = row["junk_verdict"]
    if row["manual_action"] == "photo":
        # F103: somebody looked at the frame and said it is an ordinary photo. Only the
        # ROUTE changes — the verdict is a measurement and a correction by eye is a layer
        # on top of it, so a re-run of the junk tier cannot wipe the correction.
        verdict = None
    if verdict == "document":
        # F15: a photographed document — a separate review category (not junk), its
        # own top-level folder regardless of the sort mode.
        return [i18n.folder("documents", lang)], "document"
    if verdict == "product":
        # F37-B (deep VLM tier): an item for sale — its own review folder, not junk and
        # not a memory. Only with vlm_enabled: the fast tier never returns `product`.
        return [i18n.folder("products", lang)], "product"
    if verdict is not None and verdict != "photo" and not _is_indistinguishable_meme(row):
        # F83: a meme with no camera trace falls through and is routed like a photo.
        # media_class keeps the verdict — reports and the UI still need it.
        return [i18n.folder("unsorted", lang), i18n.folder("junk", lang),
               _sanitize(verdict)], "junk"
    if mode == "event":
        if event is None:
            # F30: no event (or a group below min_event_size) → Year/month by date,
            # not a flat service folder.
            year = _year_of(row["taken_at"], row["taken_at_confidence"])
            if year is None:
                return _undated_parts(row, lang)
            taken_at = row["taken_at"] or ""
            month = taken_at[5:7] if len(taken_at) >= 7 and taken_at[5:7].isdigit() else None
            return ([year, month] if month else [year]), "no_event"
        event_name, event_year = event
        year = event_year or _year_of(row["taken_at"], row["taken_at_confidence"])
        if year is None:
            return _undated_parts(row, lang)
        return [year, _sanitize(event_name)], "event"
    year = _year_of(row["taken_at"], row["taken_at_confidence"])
    if year is None:
        return _undated_parts(row, lang)
    if mode == "city":
        country_known = bool(row["country"] or row["country_name"])
        if (row["place_confidence"] or "unknown") == "unknown" or (
                row["city"] is None and not country_known):
            return [i18n.folder("unsorted", lang), i18n.folder("no_place", lang)], "no_place"
        # online (G6): the full country name from Nominatim is already in the config
        # language; offline — localize the ISO cc via the curated dict i18n.country
        country_name = row["country_name"] or (
            i18n.country(row["country"], lang) if row["country"] else "Unknown")
        if row["city"] is None:
            # F202: the region a person named by hand — «Карелия» for frames whose city
            # nobody remembers. A level of its own in the layout and in the reason, so a
            # wrong one is visible in the plan; only a manual row reaches this branch.
            region_name = _region_display_name(row["region_geonameid"], lang, resolver)
            if region_name is not None:
                return ([_sanitize(country_name), _sanitize(region_name), year],
                        "region_only")
            # F86: the country resolved and no provider knows a settlement for these
            # coordinates (mid-ocean, a desert road). The country level keeps the one
            # place signal there is; guessing the nearest city is the F75 misplacement.
            return [_sanitize(country_name), year], "country_only"
        city_name = _city_display_name(row["city"], row["city_geonameid"], lang, resolver)
        assert city_name is not None  # row["city"] is not None here (guarded above)
        parts = [_sanitize(country_name), _sanitize(city_name), year]
        district_gid = row["district_geonameid"]
        if district_gid is not None:
            # F49: a foreign transliterated district (no localized name in
            # names.tsv) is dropped — only Country/City/Year. RU and localized
            # foreign districts (named «Убуд»/«Кута» in the base) stay.
            if not drop_unlocalized_district or resolver.has_localized_name(district_gid, lang):
                district_name = resolver.name(district_gid, lang)
                # G3: the refusal of _city_display_name — an unknown district resolves to
                # its own geonameid and has no anchor text here, so the segment is left
                # out rather than named after a number.
                if district_name != str(district_gid):
                    parts.append(_sanitize(district_name))
        elif row["district_name"]:
            # G2b online: the district as a name from Nominatim (no geonameid)
            parts.append(_sanitize(row["district_name"]))
        return parts, "city"
    # person
    if not persons:
        return [i18n.folder("unsorted", lang), i18n.folder("no_faces", lang)], "no_faces"
    if len(persons) == 1:
        return [_sanitize(persons[0][0]), year], "person"
    if strategy == "shared_folder":
        return [i18n.folder("shared", lang), year], "person_shared"
    # primary: persons are sorted by descending bbox area
    return [_sanitize(persons[0][0]), year], "person_primary"


def _load_persons(conn: sqlite3.Connection) -> dict[int, list[tuple[str, float]]]:
    """file_id -> [(label, max bbox area)], by descending area."""
    acc: dict[int, dict[str, float]] = {}
    for r in conn.execute(_CTE + "SELECT file_id, label, bbox FROM _person_files"):
        try:
            x1, y1, x2, y2 = json.loads(r["bbox"])
            area = abs((x2 - x1) * (y2 - y1))
        except (ValueError, TypeError):
            area = 0.0
        d = acc.setdefault(r["file_id"], {})
        d[r["label"]] = max(d.get(r["label"], 0.0), area)
    return {fid: sorted(d.items(), key=lambda kv: -kv[1]) for fid, d in acc.items()}


def _load_events(conn: sqlite3.Connection) -> dict[int, tuple[str, str | None]]:
    """file_id -> (event name, event year); with several — the earliest by started_at.

    The year is the first 4 chars of `events.started_at` (ISO, NOT NULL); an unparsable
    value gives None and the caller falls back to the file's own date.
    """
    out: dict[int, tuple[str, str | None]] = {}
    for r in conn.execute(
        """SELECT ef.file_id, e.name, e.started_at FROM event_files ef
           JOIN events e ON e.id = ef.event_id ORDER BY e.started_at"""):
        started = r["started_at"]
        year = started[:4] if started and started[:4].isdigit() else None
        out.setdefault(r["file_id"], (r["name"], year))
    return out


# --- F14: near-duplicates (--dedupe) -----------------------------------------

def _quality_key(file_id: int, size: int | None,
                 dims: dict[int, tuple[int, int]]) -> tuple[int, int, int]:
    """The "quality" sort key: -(width*height), -size, id (determinism)."""
    w, h = dims.get(file_id, (0, 0))
    return -(w * h), -(size or 0), file_id


def _select_best(members: list[sqlite3.Row],
                 dims: dict[int, tuple[int, int]]) -> sqlite3.Row:
    return sorted(members, key=lambda r: _quality_key(r["id"], r["size"], dims))[0]


def _resolve_near_dup_roles(
    conn: sqlite3.Connection, cfg: Config, selected_ids: set[int],
) -> tuple[dict[int, int], dict[int, int]]:
    """file_id -> group index (1-based), separately for the best and the other members.

    Groups are trimmed to the current plan selection (--where may have excluded part of
    a group), and one left with a single file is no longer a duplicate group.
    """
    groups = near_duplicate_groups(conn, cfg.index.phash_max_distance)
    trimmed: list[list[sqlite3.Row]] = []
    candidate_ids: set[int] = set()
    for group in groups:
        members = [r for r in group if r["id"] in selected_ids]
        if len(members) < 2:
            continue
        trimmed.append(members)
        candidate_ids.update(r["id"] for r in members)

    dims: dict[int, tuple[int, int]] = {}
    if candidate_ids:
        qmarks = ",".join("?" * len(candidate_ids))
        for r in conn.execute(
            f"SELECT id, width, height FROM files WHERE id IN ({qmarks})",
            tuple(candidate_ids)):
            dims[r["id"]] = (r["width"] or 0, r["height"] or 0)

    best_of: dict[int, int] = {}
    worse_of: dict[int, int] = {}
    for gi, members in enumerate(trimmed, 1):
        best = _select_best(members, dims)
        best_of[best["id"]] = gi
        for r in members:
            if r["id"] != best["id"]:
                worse_of[r["id"]] = gi
    return best_of, worse_of


# --- Transfer ---------------------------------------------------------------

_LONG_PATH_PREFIX = "\\" * 2 + "?" + "\\"   # \\?\ — written this way to survive escaping


def _fs(path: Path) -> Path:
    """F97: the form a path must take at the boundary of a FILESYSTEM call on Windows.

    The `\\\\?\\` prefix lifts MAX_PATH (260 characters), which a dest root plus a
    country/city folder plus the original name passes easily — such a file landed
    silently in `failed` on the live collection.

    The prefix also switches OFF Windows' path normalization, so what it is glued onto
    must ALREADY be absolute, backslash-separated and free of `.`/`..` — hence
    os.path.abspath first. A UNC path takes its own form:
    `\\\\server\\share` -> `\\\\?\\UNC\\server\\share`.

    Paths in the DB (moves.src/dst, files.path) NEVER carry the prefix: this exists at
    the call boundary only, and off Windows it returns the path unchanged. The
    per-component limit of 255 characters survives the prefix (verified: WinError 123 on
    a 300-character folder name) and is not defended against — every component is a short
    folder or a name that already exists on a filesystem with the same limit.
    """
    if os.name != "nt":
        return path
    text = str(path)
    if text.startswith(_LONG_PATH_PREFIX):
        return path
    full = os.path.abspath(text)
    if full.startswith(_LONG_PATH_PREFIX[:2]):
        return Path(_LONG_PATH_PREFIX + "UNC" + full[1:])
    return Path(_LONG_PATH_PREFIX + full)


class TransferError(Fault, RuntimeError):
    """Transferring a single file failed; the caller marks the move failed."""

    codes = ("sorter_copy_failed", "sorter_hash_mismatch", "sorter_dst_exists",
             "sorter_check_failed")


_pending: ContextVar[tuple[sqlite3.Connection, int] | None] = ContextVar("transfer", default=None)


@contextmanager
def _journal_copy(conn: sqlite3.Connection, move_id: int | None) -> Iterator[None]:
    assert move_id is not None
    token = _pending.set((conn, move_id))
    try:
        yield
    finally:
        _pending.reset(token)


def _identity(path: Path) -> str:
    info = path.lstat()
    return f"{info.st_dev}:{info.st_ino}" if info.st_ino else ""


def _reserve_copy(conn: sqlite3.Connection, key: int | None, name: str = "", identity: str = "") -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS transfer_stage "
                 "(id INTEGER PRIMARY KEY, name TEXT, identity TEXT)")
    conn.execute("INSERT OR REPLACE INTO transfer_stage VALUES(?,?,?)", (key, name, identity))


def _reserve_transfer(conn: sqlite3.Connection, key: int | None, src: Path, copy: bool) -> None:
    origin = _identity(_fs(src))
    conn.execute("CREATE TABLE IF NOT EXISTS transfer_restore "
                 "(id INTEGER PRIMARY KEY, path TEXT NOT NULL)")
    conn.execute("DELETE FROM transfer_restore WHERE id=?", (key,))
    _reserve_copy(conn, key, identity="" if copy else origin)
    conn.execute("CREATE TABLE IF NOT EXISTS transfer_origin "
                 "(id INTEGER PRIMARY KEY, identity TEXT)")
    conn.execute("INSERT OR REPLACE INTO transfer_origin VALUES(?,?)", (key, origin))


def _ownership(conn: sqlite3.Connection, key: int) -> tuple[str, str, str] | None:
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='transfer_stage'").fetchone():
        return None
    row = conn.execute("SELECT name, identity FROM transfer_stage WHERE id=?", (key,)).fetchone()
    if not row:
        return None
    origin = None
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='transfer_origin'").fetchone():
        origin = conn.execute("SELECT identity FROM transfer_origin WHERE id=?", (key,)).fetchone()
    return row[0], row[1], origin[0] if origin else ""


def _failed_transfer(conn: sqlite3.Connection, key: int | None, dst: Path) -> None:
    assert key is not None
    owner = _ownership(conn, key)
    if owner and owner[0] and os.path.lexists(_fs(dst)):
        # Publication may have succeeded. Leave the journal available for undo.
        return
    conn.execute("UPDATE moves SET status = 'failed' WHERE id = ?", (key,))


def _open_guard(path: Path, remove: bool) -> int:
    if sys.platform != "win32":
        return os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    import ctypes as c
    import msvcrt
    from ctypes import wintypes as w

    k = c.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, c.c_void_p, w.DWORD, w.DWORD, w.HANDLE]
    k.CreateFileW.restype = w.HANDLE
    k.CloseHandle.argtypes = [w.HANDLE]
    # Share only reads. Exclude writers, renames and deletion through verification
    # and disposition; open the reparse point itself instead of following it.
    handle = k.CreateFileW(str(path), 0x80000000 | (0x10000 if remove else 0),
                           1, None, 3, 0x00200000, None)
    if handle == c.c_void_p(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        k.CloseHandle(handle)
        raise


def _restore_windows(fd: int, dst: Path) -> None:
    if sys.platform != "win32":
        raise OSError("Windows only")
    import ctypes as c
    import msvcrt
    from ctypes import wintypes as w

    encoded = str(dst).encode("utf-16-le")

    class Rename(c.Structure):
        _fields_ = [("replace", w.BOOL), ("root", w.HANDLE), ("length", w.DWORD),
                    ("name", c.c_ubyte * (len(encoded) + 2))]

    info = Rename()
    info.length = len(encoded)
    c.memmove(c.addressof(info) + Rename.name.offset, encoded, len(encoded))
    k = c.WinDLL("kernel32", use_last_error=True)
    k.SetFileInformationByHandle.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD]
    if not k.SetFileInformationByHandle(msvcrt.get_osfhandle(fd), 3, c.byref(info), c.sizeof(info)):
        raise c.WinError(c.get_last_error())


def _dispose(fd: int, path: Path) -> None:
    if sys.platform != "win32":
        if not os.path.samestat(os.fstat(fd), path.lstat()):
            raise OSError("File was replaced")
        path.unlink()
        return
    import ctypes as c
    import msvcrt
    from ctypes import wintypes as w

    k = c.WinDLL("kernel32", use_last_error=True)
    k.SetFileInformationByHandle.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD]
    flag = w.BOOL(1)
    if not k.SetFileInformationByHandle(msvcrt.get_osfhandle(fd), 4, c.byref(flag), c.sizeof(flag)):
        raise c.WinError(c.get_last_error())


@contextmanager
def _guard(path: Path, identity: str, expected: str | None, remove: bool) -> Iterator[int]:
    fd = _open_guard(path, remove)
    try:
        info = os.fstat(fd)
        if (not identity or not stat.S_ISREG(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & 1024
                or f"{info.st_dev}:{info.st_ino}" != identity or _identity(path) != identity):
            raise OSError("Unverified file identity")
        if expected is not None:
            from .hashing import _new
            digest = _new()
            while chunk := os.read(fd, 1 << 20):
                digest.update(chunk)
            if digest.hexdigest() != expected:
                raise OSError("File contents changed")
        yield fd
    finally:
        os.close(fd)


def _remove_verified(remove: Path, keep: Path, remove_id: str, keep_id: str, expected: str) -> None:
    with _guard(remove, remove_id, expected, True) as fd:
        if keep_id == remove_id:
            if keep == remove or _identity(keep) != keep_id:
                raise OSError("Missing original link")
            _dispose(fd, remove)
        else:
            with _guard(keep, keep_id, expected, False):
                _dispose(fd, remove)


def _discard_stage(dst: Path, name: str, identity: str) -> bool:
    if name and identity and re.fullmatch(r"[.]sorta-[a-z0-9_]+[.]part", name):
        path = _fs(dst.parent / name)
        if os.path.lexists(path):
            with _guard(path, identity, None, True) as fd:
                _dispose(fd, path)
    return not os.path.lexists(_fs(dst)) or bool(identity and _identity(_fs(dst)) == identity)


def _copy_and_verify(src: Path, dst: Path, expected_hash: str) -> str:
    stage = None
    identity = ""
    pending = _pending.get()
    try:
        fd, name = tempfile.mkstemp(dir=_fs(dst.parent), prefix=".sorta-", suffix=".part")
        stage = Path(name)
        with os.fdopen(fd, "wb") as target:
            identity = _identity(stage)
            if pending:
                conn, key = pending
                _reserve_copy(conn, key, stage.name, identity)
                conn.commit()
            with _fs(src).open("rb") as source:
                shutil.copyfileobj(source, target)
            target.flush()
            os.fsync(target.fileno())
        if file_hash(stage)[0] != expected_hash:
            raise TransferError(f"the hash of the copy did not match: {src} -> {dst}",
                                "sorter_hash_mismatch", src=str(src), dst=str(dst))
        shutil.copystat(_fs(src), stage)
        if os.name == "nt":
            _publish_rename(stage, _fs(dst))
        else:
            _publish_link(stage, _fs(dst))
        return identity
    except OSError as exc:
        raise TransferError(f"copy failed: {src} -> {dst}: {exc}", "sorter_copy_failed",
                            src=str(src), dst=str(dst), error=str(exc)) from None
    finally:
        if stage is not None and stage.exists() and identity and _identity(stage) == identity:
            with _guard(stage, identity, None, True) as fd:
                _dispose(fd, stage)


def _transfer(src: Path, dst: Path, src_hash: str | None = None,
             copy: bool = False, link: bool = False, *, restore_id: str | None = None) -> None:
    """Move (copy=False), copy (copy=True) or link (link=True) src -> dst.

    Publish exclusively. On another device copy ->
    blake3 verify -> delete src. copy (C16): stage -> blake3 verify, src untouched
    either way. link (F34): os.link, falling back to the copy path on OSError (different
    volumes, FAT/exFAT) so the album is materialized anyway. Every path ends with the
    same check: dst exists and the size matches.

    F97: every FS call goes through `_fs`; the plain `src`/`dst` stay in the messages and
    in whatever the caller writes to the DB.
    """
    size = _fs(src).stat().st_size
    _fs(dst.parent).mkdir(parents=True, exist_ok=True)
    if _fs(dst).exists():
        raise TransferError(f"dst already exists, overwriting is forbidden: {dst}",
                            "sorter_dst_exists", dst=str(dst))
    if link:
        try:
            os.link(_fs(src), _fs(dst))
        except OSError as exc:
            _log.warning("album: hardlink unavailable (%s), falling back to copy: %s -> %s",
                        exc, src, dst)
            _copy_and_verify(src, dst, src_hash or file_hash(_fs(src))[0])
    elif copy:
        _copy_and_verify(src, dst, src_hash or file_hash(_fs(src))[0])
    else:
        pending = _pending.get()
        owner = _ownership(*pending) if pending else None
        guarded_id = restore_id if restore_id is not None else (owner[2] if owner else None)
        try:
            if guarded_id is not None and os.name == "nt":
                with _guard(_fs(src), guarded_id, src_hash, True) as fd:
                    _restore_windows(fd, _fs(dst))
            elif os.name == "nt":
                os.rename(_fs(src), _fs(dst))
            else:
                if restore_id and (_identity(_fs(src)) != restore_id or file_hash(_fs(src))[0] != src_hash):
                    raise TransferError(f"cannot safely restore {src}",
                                        "sorter_check_failed", dst=str(src))
                os.link(_fs(src), _fs(dst))
                os.remove(_fs(src))
        except OSError as exc:
            if guarded_id is not None and os.name == "nt" and getattr(exc, "winerror", None) != 17:
                raise TransferError(f"cannot safely transfer {src}: {exc}",
                                    "sorter_check_failed", dst=str(src)) from None
            expected = src_hash or file_hash(_fs(src))[0]
            try:
                original = guarded_id if guarded_id is not None else _identity(_fs(src))
                published = _copy_and_verify(src, dst, expected)
                _remove_verified(_fs(src), _fs(dst), original, published, expected)
            except OSError as exc:
                raise TransferError(f"cannot safely remove {src}; check both files and retry "
                                    f"undo: {dst} ({exc})", "sorter_check_failed", dst=str(dst)) from None
    if not _fs(dst).exists() or _fs(dst).stat().st_size != size:
        raise TransferError("transfer could not be verified. Keep both versions and "
                            f"compare the files before retrying: {dst}",
                            "sorter_check_failed", dst=str(dst))


def _is_the_same_file(dst: Path, src: Path, src_hash: str | None,
                      src_algo: str | None) -> bool:
    """F97: is the file already lying at `dst` the very one we would put there?

    Size first (a free stat), the blake3 of `dst` only when it matches; the SOURCE hash
    comes from the index rather than being recomputed, so a resumed apply does not pay to
    re-read what it already read. Without a hash, under another algorithm or on any
    OSError the answer is "no" and the file takes its usual `_1` suffix — wasteful, never
    destructive, while the opposite mistake would skip a file nobody ever copied.
    """
    if not src_hash:
        return False
    try:
        if _fs(dst).stat().st_size != _fs(src).stat().st_size:
            return False
        dst_hash, algo = file_hash(_fs(dst))
    except OSError:
        return False
    if src_algo and algo != src_algo:
        return False
    return dst_hash == src_hash


def _resolve_dst(target_dir: Path, src: Path, claimed: set[str],
                 src_hash: str | None = None,
                 src_algo: str | None = None) -> tuple[Path, bool, bool]:
    """dst without overwriting -> (dst, in_place, already_copied).

    Suffixes _1, _2 against the disk and the names other plan items have claimed.
    in_place=True — src == dst, nothing to do. already_copied=True (F97) — `dst` holds a
    byte-for-byte copy of the source, i.e. a previous apply into this dest wrote it.
    Before F97 that was indistinguishable from "another file of the same name" and got a
    `_1`: a second `sort --apply` into the same dest re-copied 10 021 files and 140.9 GB
    on the live collection. `_1` for a DIFFERENT file is still correct and still happens.

    Decided while the plan is built, so a dry run shows the targets an apply would use.
    """
    dst = target_dir / src.name
    if os.path.normcase(str(dst)) == os.path.normcase(str(src)):
        return src, True, False
    n = 0
    cand = dst
    while True:
        key = os.path.normcase(str(cand))
        if key not in claimed:
            if not _fs(cand).exists():
                claimed.add(key)
                return cand, False, False
            if _is_the_same_file(cand, src, src_hash, src_algo):
                # claimed too: a later file of the same name still goes on to _1
                claimed.add(key)
                return cand, False, True
        n += 1
        cand = dst.with_name(f"{dst.stem}_{n}{dst.suffix}")


# --- F236: the directories a sort created ------------------------------------
#
# A sidecar beside the database and not `moves`, which is one row per FILE (file_id NOT
# NULL). What it holds is a FACT and never a resemblance: nothing below asks whether a
# folder "looks like ours", so a folder that was already there is safe by construction.

_DIRS_JOURNAL_NAME = "moves_dirs.jsonl"


def _dirs_journal(conn: sqlite3.Connection) -> Path | None:
    """The created-directories journal beside this connection's database file.

    None when the database has no file of its own (`:memory:`): nothing is recorded and
    undo removes nothing, the outcome a journal written before F236 gets.
    """
    for _seq, name, filename in conn.execute("PRAGMA database_list"):
        if name == "main":
            return (Path(filename).resolve().parent / _DIRS_JOURNAL_NAME
                    if filename else None)
    return None


def _levels_to_create(target: Path) -> list[Path]:
    """The levels of `target` that do not exist yet, outermost first.

    `mkdir(parents=True)` makes a whole chain: a journal holding only the leaf would
    leave every intermediate level behind for good.
    """
    missing: list[Path] = []
    node = target
    while not _fs(node).exists():
        missing.append(node)
        if node.parent == node:
            break
        node = node.parent
    missing.reverse()
    return missing


def _record_created_dirs(journal: Path | None, batch_id: int, dirs: list[Path]) -> None:
    """Append the levels about to be created — written BEFORE the mkdir.

    The order of a moves row and its move: a run killed in between records a folder that
    was never created, and undo simply fails to remove it. A journal that cannot be
    written is a warning and not a failure — the files are not at stake.
    """
    if journal is None or not dirs:
        return
    try:
        with open(journal, "a", encoding="utf-8") as fh:
            for path in dirs:
                fh.write(json.dumps({"batch_id": batch_id, "dir": str(path)},
                                    ensure_ascii=False) + "\n")
    except OSError as exc:
        _log.warning("sort: the journal of created directories was not written: %s (%s)",
                     journal, exc)


def _remove_created_dirs(conn: sqlite3.Connection, batch_id: int) -> int:
    """Remove what `batch_id` recorded creating, deepest first; returns how many went.

    Deepest first, or a parent still holds its children when its turn comes. A directory
    with anything in it is skipped without a word: `rmdir` refusing it IS the rule that
    somebody else's content stays, not an error.
    """
    journal = _dirs_journal(conn)
    if journal is None or not journal.exists():
        return 0
    dirs: dict[str, Path] = {}
    try:
        with open(journal, encoding="utf-8") as fh:
            for line in fh:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue  # a blank or half-written line: the rest of the file stands
                if record.get("batch_id") != batch_id:
                    continue
                name = record.get("dir")
                if isinstance(name, str):
                    dirs.setdefault(name, Path(name))
    except OSError as exc:
        _log.warning("undo: the journal of created directories was not read: %s (%s)",
                     journal, exc)
        return 0
    removed = 0
    for path in sorted(dirs.values(), key=lambda p: len(p.parts), reverse=True):
        try:
            _fs(path).rmdir()
        except OSError:
            continue
        removed += 1
    return removed


# --- F249: will the destination take a folder at all? -------------------------
#
# Asked before the first file moves, and asked by DOING it — the same arrangement F241
# gave the trash, for the same reason: reasoning about permissions is what got this
# wrong, a probe answers. A refusal halfway through leaves half a collection laid out,
# which is worse than one that never started.


class DestinationRefused(Fault, OSError):
    """The destination will not take a directory from us.

    An `OSError` and not a `ValueError`: what it reports is the filesystem saying no, so
    every caller that already treats a failed write that way catches this unchanged.
    """

    codes = ("sort_dest_refused",)


_DEST_PROBE_PREFIX = ".sorta-dest-probe-"


def check_dest_writable(dest: Path) -> None:
    """Raise `DestinationRefused` unless `dest` takes a directory and gives it back.

    The probe goes through `_fs().mkdir()`, the very call that raised `PermissionError`
    on the live collection. It says nothing about free SPACE or about any individual
    file: an empty directory costs no blocks, so a full disk passes here and stops
    mid-run instead.

    Every level the probe had to create is taken back, deepest first — a destination
    that did not exist yet is left not existing, so the layout creates it through the
    journal that lets `undo` remove it again.
    """
    probe = dest / f"{_DEST_PROBE_PREFIX}{os.getpid()}-{threading.get_ident()}"
    created = _levels_to_create(probe)
    try:
        _fs(probe).mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DestinationRefused(
            f"the destination does not accept a folder: {dest}: {exc}",
            "sort_dest_refused", dest=str(dest), error=str(exc)) from None
    finally:
        for level in reversed(created):
            try:
                _fs(level).rmdir()
            except OSError:
                pass


# --- Plan and apply ---------------------------------------------------------

@dataclass
class PlanItem:
    file_id: int
    src: Path
    dst: Path
    in_place: bool
    target_rel: str            # path relative to dest, POSIX separators
    reason: str                # city|region_only|country_only|person|person_primary|
                               # person_shared
    #                            | event|no_place|no_faces|no_event|junk|low_date|downloaded
    #                            | dedup_delete|manual_reassign
    #                            | manual_exclude (preview only, see keep_manual_excluded)
    taken_at: str | None
    taken_at_confidence: str | None
    country: str | None
    city: str | None
    place_confidence: str | None
    gps_lat: float | None      # F23: for the report's Geo column (places gives only city/country)
    gps_lon: float | None
    persons: list[str]         # labels by descending bbox area
    event: str | None
    junk_verdict: str | None
    junk_source: str | None
    db_hash: str | None
    db_algo: str | None
    near_dup_group: int | None = None   # F14: near-duplicate group index (1-based)
    near_dup_role: str | None = None    # kept | moved | deleted
    # F97: dst already holds a byte-for-byte copy of this file — apply skips it instead
    # of writing a `_1` twin. Not in_place, which is "src and dst are one path".
    already_copied: bool = False


@dataclass
class SortReport:
    mode: str
    dest: Path
    csv_path: Path
    html_path: Path
    plan: list[PlanItem] = field(default_factory=list)
    dirs: int = 0
    batch_id: int | None = None
    moved: int = 0
    failed: int = 0
    skipped_in_place: int = 0
    # F97: NOT folded into skipped_in_place. "src and dst are one path" and "the copy is
    # already there" are different events, and one number for both is how the 140.9 GB of
    # duplicates stayed unnoticed.
    skipped_already_copied: int = 0
    # F97: apply stopped on request (should_cancel) — the report says "cancelled,
    # N of M", never a bare "done".
    cancelled: bool = False
    deleted: int = 0   # F14: --delete-worse-dupes, permanently deleted worse near-dups
    excluded: int = 0  # F16: files skipped because of --exclude/sort.exclude_dirs
    in_place: bool = False  # F28: dest not set explicitly — layout inside the source root
    # F77: NOT folded into `excluded` above — --exclude is "this directory is already
    # sorted by hand", an override is "leave this frame alone", and one number for both
    # would hide which mechanism dropped a file.
    manual_excluded: int = 0    # action='exclude': files left where they lie
    manual_reassigned: int = 0  # action='reassign': files laid out into a chosen folder


@dataclass
class UndoStats:
    batch_id: int = 0
    undone: int = 0
    missing: int = 0
    failed: int = 0
    # F97: the rollback stopped on request (should_cancel). What was already undone
    # stays undone — the rest keeps its status and a repeated undo finishes the job.
    cancelled: bool = False
    # F97: files that are OURS by journal but NOT byte-for-byte what we wrote (a copy
    # interrupted mid-write). Never deleted — the path is reported instead. Before this
    # they stayed in the result looking like ordinary photos with truncated insides.
    stray: list[str] = field(default_factory=list)
    # F236: journaled directories that were empty and were taken back. Deleting a folder
    # silently is not allowed even when it is ours, so this number reaches the summary.
    dirs_removed: int = 0


_CSV_DEDUPE_COLUMNS = ["near_dup_group", "near_dup_role"]


def _write_plan_csv(csv_path: Path, plan: list[PlanItem]) -> None:
    """The CSV diagnosis — the approval document before --apply (utf-8-sig and ';' for
    Excel). The near_dup_group/near_dup_role columns appear only when the plan holds
    near-duplicates (--dedupe)."""
    has_dedupe = any(it.near_dup_group is not None for it in plan)
    columns = _CSV_COLUMNS + _CSV_DEDUPE_COLUMNS if has_dedupe else _CSV_COLUMNS
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(columns)
        for it in plan:
            row = [
                str(it.src), it.taken_at or "", it.taken_at_confidence or "",
                it.country or "", it.city or "", it.place_confidence or "",
                ";".join(it.persons), it.event or "", it.junk_verdict or "",
                it.junk_source or "", it.target_rel, it.reason,
            ]
            if has_dedupe:
                row += [
                    str(it.near_dup_group) if it.near_dup_group is not None else "",
                    it.near_dup_role or "",
                ]
            w.writerow(row)


# --- HTML report -------------------------------------------------------------
# The precedent for sanitization/file:// links — faces.export_contact_sheet (modules
# do not import each other, so _file_uri is duplicated right here).

_THUMB_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
_THUMB_SIZE = (200, 200)


def _file_uri(path: str) -> str:
    try:
        return Path(path).as_uri()
    except ValueError:  # a POSIX path without a Windows drive
        return "file://" + quote(path)


_CONFIDENCE_LABEL = {"low": "низкая точность", "medium": "средняя точность"}


def _format_date_cell(item: PlanItem) -> str:
    """F23: the Date/time column — a human-readable date, low-confidence is marked."""
    if not item.taken_at:
        return "без даты"
    d = item.taken_at[:10]
    label = _CONFIDENCE_LABEL.get(item.taken_at_confidence or "")
    if label:
        d += f" ({label})"
    return d


def _format_geo_cell(item: PlanItem) -> str:
    """F23: the Geo column — country/city + place_confidence, coordinates (if any).

    Empty if there is neither a place nor coordinates (must not crash).
    """
    parts: list[str] = []
    place = "/".join(p for p in (item.country, item.city) if p)
    if place:
        if item.place_confidence:
            place += f" ({item.place_confidence})"
        parts.append(place)
    if item.gps_lat is not None and item.gps_lon is not None:
        parts.append(f"{item.gps_lat:.4f}, {item.gps_lon:.4f}")
    return " · ".join(parts)


def _format_people_event_cell(item: PlanItem) -> str:
    """F23: the People/Event column — do not lose the info from the former _diagnosis."""
    parts: list[str] = []
    if item.persons:
        parts.append(", ".join(item.persons))
    if item.event:
        parts.append(item.event)
    return " · ".join(parts)


def _format_category_cell(item: PlanItem) -> str:
    """F23: the Category column — reason, + junk/document verdict, + near-dup role."""
    parts = [item.reason]
    if item.junk_verdict and item.reason in ("junk", "document"):
        parts.append(item.junk_verdict)
    if item.near_dup_role:
        parts.append(_NEAR_DUP_ROLE_LABEL.get(item.near_dup_role, item.near_dup_role))
    return " · ".join(parts)


def _make_thumbnail(src: Path, dst: Path) -> bool:
    """Decode+resize src -> dst (JPEG, thumbs_dir). True on success; any failure leaves
    the report row without a preview rather than crashing the report."""
    if src.suffix.lower() not in _THUMB_EXTS:
        return False
    img = imaging.decode_rgb(src, max_edge=_THUMB_SIZE[0])
    if img is None:
        return False
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, "JPEG", quality=85)
        return True
    except Exception as exc:
        _log.warning("sort: thumbnail not created for %s: %s", src, exc)
        return False


def _generate_thumbnails(plan: list[PlanItem], thumbs_dir: Path,
                         workers: int) -> set[int]:
    """Generate plan thumbnails in parallel; returns file_ids that succeeded.

    Decoding is the heaviest report step — ~288 s serially on 2k photos — and Pillow
    releases the GIL in the C decode, so a pool helps (as in faces._prefetch_decode).
    """
    def _one(item: PlanItem) -> tuple[int, bool]:
        thumb_file = thumbs_dir / f"{item.file_id}.jpg"
        return item.file_id, _make_thumbnail(item.src, thumb_file)

    ok: set[int] = set()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for fid, success in pool.map(_one, plan):
            if success:
                ok.add(fid)
    return ok


_NEAR_DUP_ROLE_LABEL = {"kept": "оставлен", "moved": "в дубли", "deleted": "удалён"}


def _render_near_dup_section(plan: list[PlanItem]) -> str:
    """F14: the "Near-duplicates" section — by group, who is kept and who is moved or
    deleted. Empty on a plan without --dedupe."""
    groups: dict[int, list[PlanItem]] = {}
    for item in plan:
        if item.near_dup_group is not None:
            groups.setdefault(item.near_dup_group, []).append(item)
    if not groups:
        return ""
    rows: list[str] = []
    for gi in sorted(groups):
        for item in sorted(groups[gi], key=lambda it: it.near_dup_role != "kept"):
            label = _NEAR_DUP_ROLE_LABEL.get(item.near_dup_role or "", item.near_dup_role or "")
            rows.append(
                f'<tr><td>{gi}</td>'
                f'<td><a href="{escape(_file_uri(str(item.src)))}">{escape(item.src.name)}</a></td>'
                f'<td>{escape(label)}</td>'
                f'<td>{escape(item.target_rel)}</td></tr>')
    return (
        f'<section><h2>Почти-дубликаты <small>({len(groups)} групп)</small></h2>\n'
        f'<table><thead><tr><th>Группа</th><th>Файл</th><th>Статус</th>'
        f'<th>Куда</th></tr></thead>\n<tbody>\n{"".join(rows)}\n</tbody></table></section>')


def _tree_sort_key(name: str) -> tuple[int, int | str]:
    """Sort key of a tree segment: a year ascending, everything else alphabetically
    (casefold). The numeric branch exists so nothing relies on the lexicographic order of
    4-digit numbers happening to match the numeric one."""
    return (0, int(name)) if name.isdigit() else (1, name.casefold())


def _build_tree(plan: list[PlanItem]) -> dict:
    """A directory tree by target_rel segments: {"files": [...], "children": {...}}. A
    file goes into the node of its parent directory; intermediate segments are container
    nodes with no files of their own."""
    root: dict = {"files": [], "children": {}}
    for item in plan:
        node = root
        for part in Path(item.target_rel).parent.parts:
            node = node["children"].setdefault(part, {"files": [], "children": {}})
        node["files"].append(item)
    return root


_LEAF_COLUMNS = (
    ("Файл", "text"), ("Дата/время", "date"), ("Гео", "text"),
    ("Люди/Событие", "text"), ("Категория", "text"),
)


def _render_leaf_header() -> str:
    """F24: leaf headers are clickable — sort their own table (sortaSort in <script>).

    data-sort-type picks the key: 'date' takes the cell's data-sort (ISO taken_at),
    'text' its textContent. onclick passes the <th> itself, so one table is sorted.
    """
    ths = "".join(
        f'<th data-sort-type="{kind}" onclick="sortaSort(this)">{label}'
        f'<span class="sorta-sort-ind"></span></th>'
        for label, kind in _LEAF_COLUMNS
    )
    return f"<tr>{ths}</tr>"


def _render_file_rows(items: list[PlanItem], thumbs_dir: Path | None,
                      thumb_ok: set[int]) -> str:
    """A tree-leaf table: File (thumbnail F18 + file:// link) / Date·time / Geo /
    People·Event / Category (F23); headers are clickable to sort the rows of ONLY
    their own table (F24)."""
    rows: list[str] = []
    for item in items:
        img_tag = ""
        if thumbs_dir is not None and item.file_id in thumb_ok:
            thumb_file = thumbs_dir / f"{item.file_id}.jpg"
            img_tag = (f'<img src="{escape(f"{thumbs_dir.name}/{thumb_file.name}")}" '
                      f'loading="lazy" alt="">')
        # data-sort on the date cell — the full ISO taken_at, where lexicographic is
        # chronological; empty when there is no date, and sortaSort sinks empty keys.
        date_sort = escape(item.taken_at or "")
        rows.append(
            f'<tr><td>{img_tag}<a href="{escape(_file_uri(str(item.src)))}">'
            f'{escape(item.src.name)}</a></td>'
            f'<td data-sort="{date_sort}">{escape(_format_date_cell(item))}</td>'
            f'<td>{escape(_format_geo_cell(item))}</td>'
            f'<td>{escape(_format_people_event_cell(item))}</td>'
            f'<td>{escape(_format_category_cell(item))}</td></tr>')
    return (f'<table><thead>{_render_leaf_header()}</thead>\n'
            f'<tbody>\n{"".join(rows)}\n</tbody></table>')


def _render_tree_node(name: str, node: dict, depth: int, thumbs_dir: Path | None,
                      thumb_ok: set[int]) -> tuple[str, int]:
    """Recursively render a tree node as <details>; returns (html, subtree count).

    Native <details>/<summary>, no JS. The top level is open and everything deeper is
    collapsed (F21 #4 — no wall of text by default). The count is the whole subtree.
    """
    children_html: list[str] = []
    total = len(node["files"])
    for child_name in sorted(node["children"], key=_tree_sort_key):
        child_html, child_count = _render_tree_node(
            child_name, node["children"][child_name], depth + 1, thumbs_dir, thumb_ok)
        children_html.append(child_html)
        total += child_count
    files_html = _render_file_rows(node["files"], thumbs_dir, thumb_ok) if node["files"] else ""
    open_attr = " open" if depth == 0 else ""
    html = (f'<details{open_attr}><summary>{escape(name)} <small>({total})</small></summary>\n'
            f'{files_html}{"".join(children_html)}</details>\n')
    return html, total


def _write_plan_html(html_path: Path, plan: list[PlanItem], dest: Path,
                     thumbnails: bool = False, thumbnail_workers: int = 8) -> Path | None:
    """The plan HTML report: a collapsible tree by target_rel segments (F21).

    Touches neither the DB nor the files, so it is tested apart from the moves. Returns
    thumbs_dir when thumbnails are on; they are generated first, in parallel (F18).
    """
    thumbs_dir = html_path.parent / f"{html_path.stem}_thumbs" if thumbnails else None
    thumb_ok: set[int] = set()
    if thumbnails and thumbs_dir is not None:
        thumb_ok = _generate_thumbnails(plan, thumbs_dir, thumbnail_workers)

    tree = _build_tree(plan)
    top_html: list[str] = []
    if tree["files"]:  # defensive case: a file without a directory segment — should not happen
        top_html.append(_render_file_rows(tree["files"], thumbs_dir, thumb_ok))
    for name in sorted(tree["children"], key=_tree_sort_key):
        node_html, _count = _render_tree_node(
            name, tree["children"][name], 0, thumbs_dir, thumb_ok)
        top_html.append(node_html)

    html = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<title>План сортировки: {escape(dest.name)} ({len(plan)} файлов)</title>
<style>
body {{ font-family: sans-serif; margin: 1rem; }}
h2 {{ margin-top: 2rem; overflow-wrap: anywhere; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ text-align: left; padding: 4px 8px; border-bottom: 1px solid #ddd; vertical-align: middle; }}
img {{ width: 64px; height: 64px; object-fit: cover; border-radius: 4px;
      vertical-align: middle; margin-right: 6px; }}
details {{ margin-left: 1rem; }}
summary {{ cursor: pointer; font-weight: bold; margin: 0.3rem 0; overflow-wrap: anywhere; }}
details table {{ margin: 0.2rem 0 0.6rem 1rem; width: calc(100% - 1rem); }}
.tree-controls {{ margin: 0.5rem 0; }}
.tree-controls button {{ margin-right: 0.5rem; padding: 4px 10px; cursor: pointer; }}
th[data-sort-type] {{ cursor: pointer; user-select: none; }}
.sorta-sort-ind {{ font-size: 0.75em; }}
.sorta-top {{ position: fixed; right: 1.2rem; bottom: 1.2rem; padding: 8px 12px;
      cursor: pointer; border-radius: 6px; opacity: 0.85; z-index: 1000; }}
.sorta-top:hover {{ opacity: 1; }}
</style></head><body>
<h1>План сортировки: {escape(dest.name)} <small>({len(plan)} файлов)</small></h1>
{_render_near_dup_section(plan)}
<div class="tree-controls">
<button type="button" id="sorta-expand-all">Развернуть всё</button>
<button type="button" id="sorta-collapse-all">Свернуть всё</button>
</div>
<div class="tree">
{"".join(top_html)}
</div>
<button type="button" id="sorta-top" class="sorta-top" title="Наверх">↑ Наверх</button>
<script>
document.getElementById('sorta-expand-all').addEventListener('click', function () {{
  document.querySelectorAll('details').forEach(function (d) {{ d.open = true; }});
}});
document.getElementById('sorta-collapse-all').addEventListener('click', function () {{
  document.querySelectorAll('details').forEach(function (d) {{ d.open = false; }});
}});
document.getElementById('sorta-top').addEventListener('click', function () {{
  window.scrollTo({{ top: 0, behavior: 'smooth' }});
}});
function sortaSort(th) {{
  // Sort only the table containing the selected header.
  // Other tables in the report keep their current order.
  var table = th.closest('table');
  var tbody = table.querySelector('tbody');
  var headCells = th.parentNode.children;
  var idx = Array.prototype.indexOf.call(headCells, th);
  var type = th.getAttribute('data-sort-type');
  var dir = th.getAttribute('data-sort-dir') === 'asc' ? 'desc' : 'asc';
  Array.prototype.forEach.call(headCells, function (h) {{
    h.removeAttribute('data-sort-dir');
    var ind = h.querySelector('.sorta-sort-ind');
    if (ind) {{ ind.textContent = ''; }}
  }});
  th.setAttribute('data-sort-dir', dir);
  var ownInd = th.querySelector('.sorta-sort-ind');
  if (ownInd) {{ ownInd.textContent = dir === 'asc' ? ' ▲' : ' ▼'; }}
  function sortaKey(row) {{
    var cell = row.children[idx];
    if (!cell) {{ return ''; }}
    if (type === 'date') {{ return cell.getAttribute('data-sort') || ''; }}
    return cell.textContent.trim().toLowerCase();
  }}
  var rows = Array.prototype.slice.call(tbody.children);
  rows.sort(function (a, b) {{
    var ka = sortaKey(a), kb = sortaKey(b);
    var ea = ka === '', eb = kb === '';
    if (ea || eb) {{ return ea === eb ? 0 : (ea ? 1 : -1); }}
    if (ka === kb) {{ return 0; }}
    var cmp = ka < kb ? -1 : 1;
    return dir === 'asc' ? cmp : -cmp;
  }});
  rows.forEach(function (r) {{ tbody.appendChild(r); }});
}}
</script>
</body></html>
"""
    html_path.write_text(html, encoding="utf-8")
    return thumbs_dir


def _record_failed(conn: sqlite3.Connection, batch_id: int, item: PlanItem,
                   hash_value: str) -> None:
    conn.execute(
        "INSERT INTO moves (batch_id, file_id, src, dst, hash, status) "
        "VALUES (?, ?, ?, ?, ?, 'failed')",
        (batch_id, item.file_id, str(item.src), str(item.dst), hash_value))
    conn.commit()


def _precheck_hash(conn: sqlite3.Connection, batch_id: int, item: PlanItem,
                   report: SortReport) -> str | None:
    """Hash verification before the move — a safeguard against a stale index."""
    try:
        src_hash, algo = file_hash(_fs(item.src))
    except OSError as exc:
        _log.warning("sort: source unavailable, skipping: %s (%s)", item.src, exc)
        _record_failed(conn, batch_id, item, item.db_hash or "")
        report.failed += 1
        return None
    if item.db_hash and item.db_algo == algo and src_hash != item.db_hash:
        _log.warning("sort: the file changed after indexing, skipping: %s", item.src)
        _record_failed(conn, batch_id, item, src_hash)
        report.failed += 1
        return None
    return src_hash


# The rows every layout decision is made from — ONE select, used by the plan itself and
# by the destination preview below (F174).
#
# F85c: `mp.file_id IS NULL` and not COALESCE per column — a manual row wins as a WHOLE,
# so a hand-picked city cannot end up under an inferred country and the automatic
# district cannot survive under a replaced city. `country_name` is dropped for such a row
# on purpose: it is the provider's spelling of the OLD country, and _target_parts
# localizes the cc through i18n.country when it is absent.
#
# F174: the FIRST placeholder is the manual action to ASSUME for these files — NULL for
# the plan, 'photo' for the preview of "where would this frame go if I returned it". It
# sits in the SELECT list, so it binds before the parameters of `{cond}`.
_PLAN_ROWS_SQL = _CTE + """SELECT f.id, f.path, f.taken_at, f.taken_at_confidence,
           f.hash, f.hash_algo, f.not_personal, f.gps_lat, f.gps_lon,
           f.camera_make, f.camera_model,
           CASE WHEN mp.file_id IS NULL THEN p.country ELSE mp.country END AS country,
           CASE WHEN mp.file_id IS NULL THEN p.country_name END AS country_name,
           CASE WHEN mp.file_id IS NULL THEN p.city ELSE mp.city END AS city,
           CASE WHEN mp.file_id IS NULL THEN p.confidence
                ELSE 'manual' END AS place_confidence,
           CASE WHEN mp.file_id IS NULL THEN p.city_geonameid
                ELSE mp.city_geonameid END AS city_geonameid,
           -- F202: no CASE here — `places` has no region column at all, because a region
           -- is never inferred. It comes from the manual row or from nowhere.
           mp.region_geonameid AS region_geonameid,
           CASE WHEN mp.file_id IS NULL THEN p.district_geonameid END AS district_geonameid,
           CASE WHEN mp.file_id IS NULL THEN p.district_name END AS district_name,
           mc.verdict AS junk_verdict, mc.source AS junk_source,
           dc.action AS dedup_action,
           COALESCE(?, mo.action) AS manual_action, mo.target AS manual_target
       FROM files f
       LEFT JOIN places p ON p.file_id = f.id
       LEFT JOIN manual_places mp ON mp.file_id = f.id
       LEFT JOIN media_class mc ON mc.file_id = f.id
       LEFT JOIN dedup_choice dc ON dc.file_id = f.id
       LEFT JOIN manual_overrides mo ON mo.file_id = f.id
       WHERE f.dup_of IS NULL AND f.error IS NULL AND {cond}
       ORDER BY f.path"""


@dataclass(frozen=True)
class Destination:
    """Where one file will lie after the next apply — the layout segments and the reason.

    `reason` is the plan's own stable English code and not a sentence: the caller phrases
    it, as the CSV and the web app phrase `PlanItem.reason`.
    """
    file_id: int
    parts: tuple[str, ...]
    reason: str

    @property
    def folder(self) -> str:
        """The target DIRECTORY relative to the sort root, POSIX separators — what
        `Path(PlanItem.target_rel).parent` carries. The file name is not here: it depends
        on what already lies at the target, which only `_resolve_dst` knows."""
        return "/".join(self.parts)


def destinations(cfg: Config, conn: sqlite3.Connection, mode: str,
                 file_ids: Sequence[int],
                 assume_action: str | None = None) -> dict[int, Destination]:
    """F174: where the given files will go, computed WITHOUT planning the collection.

    The layout is a pure function of rows already in the database, so the answer for a
    handful of files costs one query. It must not become a SECOND copy of the layout
    rules — a caption with its own code starts lying at the first edit of `_target_parts`
    — so this reads `_PLAN_ROWS_SQL` and calls `_target_parts`, and nothing else.

    `assume_action` is the `manual_overrides.action` to pretend these files carry, so a
    caption can state where a correction WOULD put the frame before it is written. None
    reads the marks as they stand.

    NOT answered here, being decisions of a whole run rather than of a frame: the
    `--exclude` directories, the near-duplicate roles and the name-conflict suffix. This
    is the target FOLDER. Nothing is written and no file is touched.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; allowed are: {', '.join(MODES)}")
    ids = [int(fid) for fid in file_ids]
    if not ids:
        return {}
    lang = i18n.normalize_lang(cfg.raw.get("language"))
    drop_unlocalized_district = bool(
        getattr(cfg.sort, "drop_unlocalized_district", True))
    resolver = GeoResolver()
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(_PLAN_ROWS_SQL.format(cond=f"f.id IN ({placeholders})"),
                        [assume_action, *ids]).fetchall()
    # Both loaders walk the whole table, so only the mode that needs one runs it: a
    # caption under a page of cards must not scan every face in the archive.
    persons = _load_persons(conn) if mode == "person" else {}
    events = _load_events(conn) if mode == "event" else {}
    strategy = str(cfg.sort.multi_person)
    out: dict[int, Destination] = {}
    for r in rows:
        parts, reason = _target_parts(mode, strategy, r, persons.get(r["id"], []),
                                      events.get(r["id"]), lang, resolver,
                                      drop_unlocalized_district)
        out[int(r["id"])] = Destination(int(r["id"]), tuple(parts), reason)
    return out


def plan_and_sort(cfg: Config, conn: sqlite3.Connection, mode: str,
                  dest: Path | None, apply: bool = False,
                  copy: bool = False,
                  where: Sequence[str] | None = None,
                  thumbnails: bool = False,
                  dedupe: bool = False,
                  delete_worse_dupes: bool = False,
                  exclude: Sequence[str] | None = None,
                  write_reports: bool = True,
                  keep_manual_excluded: bool = False,
                  progress: Callable[[int, int], None] | None = None,
                  should_cancel: Callable[[], bool] | None = None) -> SortReport:
    """Build a layout plan; with apply=True move files with journaling.

    Dry-run (default): a summary plus the CSV and HTML plan next to the DB, and no FS or
    journal operation at all. thumbnails=True adds a thumbnail cache beside the HTML
    (decoding is heavy, hence a flag). write_reports=False skips the artefacts and still
    fills in the paths they WOULD have had — the UI reads the plan into memory, and every
    rebuild used to drop six files into report_output/ because somebody opened a tab.

    F28: dest=None lays out IN PLACE, under cfg.sources[0], and needs exactly one source
    (a common parent of several cannot be guessed). apply=True then warns that the
    ORIGINAL tree is being restructured. Idempotency comes from _resolve_dst /
    PlanItem.in_place and does not depend on dest matching the source. copy=True (C16)
    copies instead of moving, leaving files.path alone, and is journaled as
    operation='copy' so undo deletes the copies rather than restoring src.

    F16 (--exclude): the already-hand-sorted directories (a folder and its subfolders, by
    path boundary) leave the plan before layout, near-dup grouping and the reports; the
    files stay in the index and the count is report.excluded. The F77 corrections of the
    module docstring drop out at the same point, under their own counters.

    keep_manual_excluded=True is for the web app's PREVIEW only: files marked "leave
    alone" stay in the plan with reason='manual_exclude' and the target they would have
    had, so the grid can still show and unmark them. Forced off whenever apply=True.

    F14 (--dedupe): within the current selection the best near-duplicate by quality
    (width*height, then size) is sorted normally and the rest go to _Duplicates/. Needs a
    computed pHash, otherwise a hint and an empty plan, as in `dupes --near`.
    delete_worse_dupes=True PERMANENTLY deletes the worse ones instead — undo cannot
    bring them back, and moves keeps status='deleted' for the audit.

    F97 (should_cancel): polled at the START of each file, before the moves row is
    written, and it BREAKS rather than raising — an exception would fly past the code
    that closes the batch, and a batch with finished_at=NULL is what undo has to read
    after a cancel. Not inside `_transfer`: a half-copied file must finish or be removed,
    which `_copy_and_verify` guarantees. A second apply into the same dest does not
    re-copy what the first wrote, without which a run could be stopped but not continued.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; allowed are: {', '.join(MODES)}")
    strategy = str(cfg.sort.multi_person)
    if strategy not in _MULTI_PERSON:
        raise ValueError(f"sort.multi_person: {strategy!r}; "
                         f"allowed are: {', '.join(_MULTI_PERSON)}")
    if delete_worse_dupes and not dedupe:
        raise ValueError("--delete-worse-dupes requires --dedupe")
    lang = i18n.normalize_lang(cfg.raw.get("language"))
    # sort.drop_unlocalized_district is not typed in SortConfig yet.
    drop_unlocalized_district = bool(
        getattr(cfg.sort, "drop_unlocalized_district", True))
    if delete_worse_dupes:
        print(i18n.cli_text("cli.sort.warn_delete_dupes", lang))
    in_place_run = dest is None
    if dest is None:
        if len(cfg.sources) != 1:
            raise ValueError(
                "an in-place layout needs a single source; "
                "pass --dest or leave one directory in sources")
        dest = cfg.sources[0]
    if in_place_run and apply:
        print(i18n.cli_text("cli.sort.warn_in_place", lang,
                            path=Path(dest).resolve()))
    conn.create_function("casefold", 1, _sql_casefold, deterministic=True)
    resolver = GeoResolver()  # G3: lazy loading of bundled data on first access
    cond, params = parse_where(where or [], lang, resolver)
    dest = Path(dest).resolve()

    if dedupe:
        have_phash = conn.execute(
            "SELECT COUNT(*) FROM files WHERE phash IS NOT NULL").fetchone()[0]
        if not have_phash:
            print(i18n.cli_text("cli.dupes.no_phash", lang))  # same sentence as `dupes`
            placeholder = _report_dir(cfg) / "sort_plan_no_phash"
            return SortReport(mode=mode, dest=dest,
                              csv_path=placeholder.with_suffix(".csv"),
                              html_path=placeholder.with_suffix(".html"))

    rows = conn.execute(_PLAN_ROWS_SQL.format(cond=cond), [None, *params]).fetchall()

    excludes = _resolve_excludes(cfg, exclude)
    excluded_count = 0
    if excludes:
        kept_rows = []
        for r in rows:
            if _is_excluded(Path(r["path"]).resolve(), excludes):
                excluded_count += 1
            else:
                kept_rows.append(r)
        rows = kept_rows

    # F77: "leave alone" is not a target folder, so the file leaves the plan here —
    # before layout, near-dup grouping and the reports. keep_manual_excluded (preview
    # only) keeps the rows, flagged reason='manual_exclude' below, and they take part in
    # nothing that moves a file.
    manual_excluded_count = 0
    keep_excluded = keep_manual_excluded and not apply
    if any(r["manual_action"] == "exclude" for r in rows):
        kept_rows = []
        for r in rows:
            if r["manual_action"] == "exclude":
                manual_excluded_count += 1
                if keep_excluded:
                    kept_rows.append(r)
            else:
                kept_rows.append(r)
        rows = kept_rows

    persons_by_file = _load_persons(conn)
    events_by_file = _load_events(conn)

    row_targets: list[tuple[sqlite3.Row, list[str], str,
                           list[tuple[str, float]], tuple[str, str | None] | None]] = []
    manual_reassigned_count = 0
    for r in rows:
        persons = persons_by_file.get(r["id"], [])
        event = events_by_file.get(r["id"])
        parts, reason = _target_parts(mode, strategy, r, persons, event, lang, resolver,
                                      drop_unlocalized_district)
        if reason == "manual_reassign":
            manual_reassigned_count += 1
        if r["manual_action"] == "exclude":
            # only reachable with keep_excluded (preview): the automatic target stays,
            # the reason says the file is not going anywhere
            reason = "manual_exclude"
        row_targets.append((r, parts, reason, persons, event))

    near_dup_best: dict[int, int] = {}
    near_dup_worse: dict[int, int] = {}
    if dedupe:
        # These leave the grouping BEFORE the best is picked: such a file at a higher
        # resolution would otherwise win its group and pull a normal photo into
        # _Duplicates. dedup_delete and manual_reassign are decisions a person made, and
        # a near-dup role must not overwrite the folder they chose.
        sortable_ids = {r["id"] for r, _parts, reason, _p, _e in row_targets
                        if reason not in ("junk", "document", "not_personal",
                                          "dedup_delete", "manual_reassign",
                                          "manual_exclude")}
        near_dup_best, near_dup_worse = _resolve_near_dup_roles(conn, cfg, sortable_ids)

    claimed: set[str] = set()
    plan: list[PlanItem] = []
    for r, parts, reason, persons, event in row_targets:
        near_dup_group: int | None = None
        near_dup_role: str | None = None
        if r["id"] in near_dup_best:
            near_dup_group, near_dup_role = near_dup_best[r["id"]], "kept"
        elif r["id"] in near_dup_worse:
            near_dup_group = near_dup_worse[r["id"]]
            near_dup_role = "deleted" if delete_worse_dupes else "moved"
            parts = [i18n.folder("duplicates", lang)]
            reason = "near_dup_delete" if delete_worse_dupes else "near_dup"
        src = Path(r["path"])
        dst, in_place, already_copied = _resolve_dst(
            dest.joinpath(*parts), src, claimed, r["hash"], r["hash_algo"])
        try:
            target_rel = dst.relative_to(dest).as_posix()
        except ValueError:  # only on a path-case divergence on Windows
            target_rel = dst.as_posix()
        plan.append(PlanItem(
            file_id=r["id"], src=src, dst=dst, in_place=in_place,
            target_rel=target_rel, reason=reason,
            taken_at=r["taken_at"], taken_at_confidence=r["taken_at_confidence"],
            # G3: the city is carried in the layout language and not as the English
            # anchor of `places` — a plan that files a frame under «Санкт-Петербург»
            # while its Geo column says «St Petersburg» reads as two places. The country
            # stays as the DB has it and is localized where it is FORMATTED.
            country=r["country"],
            city=_city_display_name(r["city"], r["city_geonameid"], lang, resolver),
            place_confidence=r["place_confidence"],
            gps_lat=r["gps_lat"], gps_lon=r["gps_lon"],
            persons=[label for label, _area in persons],
            event=event[0] if event else None,
            junk_verdict=r["junk_verdict"], junk_source=r["junk_source"],
            db_hash=r["hash"], db_algo=r["hash_algo"],
            near_dup_group=near_dup_group, near_dup_role=near_dup_role,
            already_copied=already_copied))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"sort_plan_{mode}_{stamp}"
    csv_path = _report_dir(cfg) / f"{stem}.csv"
    html_path = csv_path.with_name(f"{stem}.html")
    if write_reports:
        _write_plan_csv(csv_path, plan)
        thumb_workers = cfg.sort.thumbnail_workers or min(8, os.cpu_count() or 4)
        _write_plan_html(html_path, plan, dest, thumbnails=thumbnails,
                         thumbnail_workers=thumb_workers)
    report = SortReport(mode=mode, dest=dest, csv_path=csv_path, html_path=html_path,
                        plan=plan, dirs=len({it.dst.parent for it in plan}),
                        excluded=excluded_count, in_place=in_place_run,
                        manual_excluded=manual_excluded_count,
                        manual_reassigned=manual_reassigned_count)
    excluded_note = (i18n.cli_text("cli.sort.plan_excluded", lang, n=excluded_count)
                     if excludes else "")
    # F77: reported on their own — a person's decision, not a rule from the config.
    manual_note = ""
    if manual_excluded_count or manual_reassigned_count:
        manual_note = i18n.cli_text("cli.sort.plan_manual", lang,
                                    reassigned=manual_reassigned_count,
                                    excluded=manual_excluded_count)
    where_note = (i18n.cli_text("cli.sort.plan_paths", lang,
                                csv=csv_path, html=html_path) if write_reports else "")
    # The command echo stays untranslated on purpose: it is what the reader would type.
    print(f"sort --by {mode}{' --apply' if apply else ' (dry-run)'}: "
          + i18n.cli_text("cli.sort.plan_counts", lang,
                          files=len(plan), dirs=report.dirs)
          + f"{where_note}{excluded_note}{manual_note}")
    if not apply:
        return report

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cur = conn.execute(
        "INSERT INTO move_batches (mode, dest_root, started_at, operation) VALUES (?, ?, ?, ?)",
        (mode, str(dest), now, "copy" if copy else "move"))
    batch_id = cur.lastrowid
    conn.commit()
    assert batch_id is not None
    report.batch_id = batch_id
    dirs_journal = _dirs_journal(conn)

    for i, item in enumerate(plan, 1):
        if should_cancel is not None and should_cancel():
            # F97: break, never raise — the batch below MUST get its finished_at
            _log.info("sort: cancelled on request, %d of %d transferred",
                      report.moved, len(plan))
            report.cancelled = True
            break
        if progress:
            progress(i, len(plan))
        if item.in_place:
            report.skipped_in_place += 1
            continue
        if item.already_copied:
            # F97: already in the target from an earlier apply — a moves row here would
            # journal a non-event.
            report.skipped_already_copied += 1
            continue
        src_hash = _precheck_hash(conn, batch_id, item, report)
        if src_hash is None:
            continue
        cur = conn.execute(
            "INSERT INTO moves (batch_id, file_id, src, dst, hash, status) "
            "VALUES (?, ?, ?, ?, ?, 'planned')",
            (batch_id, item.file_id, str(item.src), str(item.dst), src_hash))
        move_id = cur.lastrowid
        _reserve_transfer(conn, move_id, item.src, copy)
        conn.commit()  # invariant: the journal is committed BEFORE the FS operation
        if item.near_dup_role == "deleted":
            try:
                _fs(item.src).unlink()
            except OSError as exc:
                _log.warning("sort: the deletion failed, skipping: %s (%s)", item.src, exc)
                conn.execute("UPDATE moves SET status = 'failed' WHERE id = ?", (move_id,))
                conn.commit()
                report.failed += 1
                continue
            conn.execute("UPDATE moves SET status = 'deleted' WHERE id = ?", (move_id,))
            conn.commit()
            report.deleted += 1
            continue
        _record_created_dirs(dirs_journal, batch_id, _levels_to_create(item.dst.parent))
        try:
            with _journal_copy(conn, move_id):
                _transfer(item.src, item.dst, src_hash, copy=copy)
        except TransferError as exc:
            _log.warning("sort: %s", exc)
            _failed_transfer(conn, move_id, item.dst)
            conn.commit()
            report.failed += 1
            continue
        conn.execute("UPDATE moves SET status = 'done' WHERE id = ?", (move_id,))
        if not copy:
            # copy: the original is untouched, files.path keeps pointing to src
            conn.execute("UPDATE files SET path = ? WHERE id = ?",
                         (str(item.dst), item.file_id))
        conn.commit()
        report.moved += 1

    conn.execute(
        "UPDATE move_batches SET finished_at = ? WHERE id = ?",
        (datetime.now(timezone.utc).isoformat(timespec="seconds"), batch_id))
    conn.commit()
    return report


def _finish_restore(conn: sqlite3.Connection, row: sqlite3.Row, restore: Path) -> None:
    conn.execute("UPDATE moves SET status = 'undone' WHERE id = ?", (row["id"],))
    conn.execute("UPDATE files SET path = ? WHERE id = ?", (str(restore), row["file_id"]))
    conn.execute("DELETE FROM transfer_restore WHERE id=?", (row["id"],))
    conn.execute("DELETE FROM transfer_stage WHERE id=?", (-row["id"],))
    conn.commit()


def _resume_restore(conn: sqlite3.Connection, row: sqlite3.Row, dst: Path,
                    identity: str, stats: UndoStats) -> bool:
    """Finish only a published, verified reverse move on an explicit undo request."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='transfer_restore'").fetchone():
        return False
    saved = conn.execute("SELECT path FROM transfer_restore WHERE id=?", (row["id"],)).fetchone()
    if not saved:
        return False
    restore = Path(saved[0])
    try:
        stage = _ownership(conn, -row["id"])
        if not stage or not _discard_stage(restore, stage[0], stage[1]):
            raise OSError("Unverified restore target")
        if not os.path.lexists(_fs(restore)):
            if os.path.lexists(_fs(dst)):
                return False
            raise OSError("Both paths missing")
        if os.path.lexists(_fs(dst)):
            if not stage[0] or identity == stage[1]:
                raise OSError("Ambiguous restore target")
            _remove_verified(_fs(dst), _fs(restore), identity, stage[1], row["hash"])
        with _guard(_fs(restore), stage[1], row["hash"], False):
            _finish_restore(conn, row, restore)
        stats.undone += 1
    except OSError:
        stats.failed += 1
        stats.stray.append(str(restore))
    return True


def undo(conn: sqlite3.Connection, batch_id: int | None = None,
         progress: Callable[[int, int], None] | None = None,
         should_cancel: Callable[[], bool] | None = None) -> UndoStats:
    """Undo a batch by the journal in reverse order.

    batch_id=None — the last batch with completed or pending transfers, so repeated
    calls pop batches like a stack. A missing dst is logged, keeps its 'done' status and
    does not stop the rollback; an occupied src is restored as _1, _2, ...

    operation='copy' (C16) is a different rollback: dst is deleted after a hash check and
    src is untouched, because the original never moved. On a mismatch the copy is NOT
    deleted (status stays 'done', failed++) — it is unclear what changed. operation='link'
    (F34) takes the same path: dst is a hardlink or a copy fallback, safe to delete.

    F97 (should_cancel): polled per row, `break` and never an exception, as in
    plan_and_sort and for a stronger reason — undoing a copy batch re-hashes every copy
    (blake3 over 220 GB is minutes to tens of minutes). Processed rows keep their new
    status, the rest keep the old one, and a repeated undo finishes the job.

    Only undo files with matching journal identity and contents. Preserve the
    ownership record on conflict so retries cannot mistake another file for ours.

    F97: a batch left with finished_at=NULL is closed here, or it goes on looking like
    "running right now" forever.

    F236: the empty directories the batch created are taken back at the end, from the
    sidecar journal (`_remove_created_dirs`). A batch journaled before that feature names
    no directories, and its rollback removes none.
    """
    if batch_id is None:
        row = conn.execute(
            "SELECT MAX(batch_id) AS last_id FROM moves WHERE status IN ('done', 'planned')"
        ).fetchone()
        if row is None or row["last_id"] is None:
            raise ValueError("undo: no finished transfers to roll back")
        batch_id = int(row["last_id"])
    batch = conn.execute(
        "SELECT operation FROM move_batches WHERE id = ?", (batch_id,)).fetchone()
    operation = batch["operation"] if batch else "move"
    rows = conn.execute(
        "SELECT id, file_id, src, dst, hash, status FROM moves "
        "WHERE batch_id = ? AND status IN ('done', 'planned') ORDER BY id DESC",
        (batch_id,)).fetchall()
    stats = UndoStats(batch_id=batch_id)
    for i, r in enumerate(rows, 1):
        if should_cancel is not None and should_cancel():
            _log.info("undo: cancelled on request, %d of %d rolled back",
                      stats.undone, len(rows))
            stats.cancelled = True
            break
        if progress:
            progress(i, len(rows))
        src, dst = Path(r["src"]), Path(r["dst"])
        tail = r["status"] == "planned"
        owner = _ownership(conn, r["id"])
        name, identity, origin = owner or ("", "", "")
        try:
            owned = _discard_stage(dst, name, identity)
        except OSError:
            owned = False
        if not owned:
            stats.stray.append(str(dst))
            if not tail:
                stats.failed += 1
            continue
        if _resume_restore(conn, r, dst, identity, stats):
            continue
        if not _fs(dst).exists():
            if tail:
                try:
                    with _guard(_fs(src), origin, r["hash"], False):
                        conn.execute("UPDATE moves SET status = 'undone' WHERE id = ?", (r["id"],))
                        conn.commit()
                except FileNotFoundError:
                    stats.missing += 1
                except OSError:
                    stats.failed += 1
                    stats.stray.append(str(src))
                continue
            _log.warning("undo: dst is missing, the status stays 'done': %s", dst)
            stats.missing += 1
            continue
        try:
            dst_hash = file_hash(_fs(dst))[0]
        except OSError as exc:
            _log.warning("undo: the copy is unavailable, skipping: %s (%s)", dst, exc)
            stats.failed += 1
            continue
        if dst_hash != r["hash"]:
            if tail:
                _log.warning("undo: broken copy of an interrupted transfer, "
                             "NOT deleted: %s", dst)
                stats.stray.append(str(dst))
                continue
            _log.warning("undo: the hash of the copy did not match, the copy was "
                         "NOT deleted: %s", dst)
            stats.failed += 1
            continue
        if operation in ("copy", "link") or (tail and name and _fs(src).exists()):
            try:
                _remove_verified(_fs(dst), _fs(src), identity, origin, r["hash"])
            except OSError as exc:
                _log.warning("undo: check both files and retry: %s (%s)", dst, exc)
                stats.stray.append(str(dst))
                stats.failed += 1
                continue
            conn.execute("UPDATE moves SET status = 'undone' WHERE id = ?", (r["id"],))
            conn.commit()
            stats.undone += 1
            continue
        restore, n = src, 0
        while _fs(restore).exists():
            n += 1
            restore = src.with_name(f"{src.stem}_{n}{src.suffix}")
        if n:
            _log.warning("undo: %s is taken, restoring as %s", src, restore.name)
        try:
            if _identity(_fs(dst)) != identity:
                raise OSError("Destination was replaced")
            # Negative stage IDs separate rollback copies from the forward journal.
            conn.execute("CREATE TABLE IF NOT EXISTS transfer_restore "
                         "(id INTEGER PRIMARY KEY, path TEXT NOT NULL)")
            conn.execute("INSERT OR REPLACE INTO transfer_restore VALUES(?, ?)",
                         (r["id"], str(restore)))
            _reserve_copy(conn, -r["id"], identity=identity)
            conn.commit()
            with _journal_copy(conn, -r["id"]):
                _transfer(dst, restore, r["hash"], restore_id=identity)
        except (TransferError, OSError) as exc:
            _log.warning("undo: %s", exc)
            stats.failed += 1
            continue
        _finish_restore(conn, r, restore)
        stats.undone += 1
    stats.dirs_removed = _remove_created_dirs(conn, batch_id)
    conn.execute(
        "UPDATE move_batches SET finished_at = ? WHERE id = ? AND finished_at IS NULL",
        (datetime.now(timezone.utc).isoformat(timespec="seconds"), batch_id))
    conn.commit()
    return stats


# --- F34: album engine (export a person/event slice into a named folder) ----------
#
# An album is a targeted export of an index slice and not a full layout: the canonical
# files of a person (cluster merges included, F31) or an event, optionally narrowed by
# --where, flat into dest/<album_name>/. The base city layout is untouched — an album is
# an extra view (link/copy) or, on request, a removal from the pool (move). Journal and
# undo are the shared move_batches/moves mechanism.

# F129: `query` is the one whose slice is written down nowhere. The selector is the words
# a person typed and it selects the top of a RANKING over the stored CLIP vectors
# (search.py), `features.search_limit` frames, best first. There is no threshold in it and
# there will not be one: the score orders frames against each other and says nothing in
# absolute terms, so the album is a sample to look through, not a claim about each frame.
#
# The class slices are one `media_class.verdict` each, over the same canonical, readable
# population every other counter uses, so an album and its bucket's counter are the same
# number by construction. `document` is deliberately absent and is a CONFIG question:
# `vlm.exclude_classes` (F133) already means "this class is private" and `plan_album`
# reads that key, so a class moved INTO it loses its album along with its preview.
CLASS_ALBUM_KINDS = ("product", "screenshot", "meme")

# The quality slices of the "Review" workspace (F126), selecting on `frame_quality`;
# `blurred` uses the SAME window the workspace lists (`quality_slice_where`).
#
# F150's `low_resolution` is the odd one: nothing measured it. The other two read a number
# a model or a filter left behind, this one reads `files.width * files.height` — what the
# picture IS. It is grouped here because the JOB is the same (look and decide whether the
# frame stays), not because the signal is.
QUALITY_ALBUM_KINDS = ("blurred", "eyes_closed", "low_resolution")

# F152: `people`, `group` and `portrait` come straight off the `faces` table, so
# membership is a FACT about boxes rather than an estimate. What the fact is worth was
# measured on 500 labelled frames: 77% of the frames a person calls "people", 64% of
# "children". The ceiling is the detector, not a threshold, which is why the interface
# says "a face was found". See FACE_SLICES below for the three rules.
FACE_ALBUM_KINDS = ("people", "group", "portrait")

ALBUM_KINDS = (("person", "event", "animal", "query")
               + CLASS_ALBUM_KINDS + QUALITY_ALBUM_KINDS + FACE_ALBUM_KINDS)
ALBUM_MODES = ("link", "copy", "move")

# The kinds with nothing to select INSIDE them: one animal view, one products bucket, one
# blurred list. An empty selector is accepted for these and only these — for a person, an
# event or a query it IS the subject, and gathering "everything" would be the wrong
# answer to a client that lost it.
SELECTORLESS_ALBUM_KINDS = (("animal",) + CLASS_ALBUM_KINDS + QUALITY_ALBUM_KINDS
                            + FACE_ALBUM_KINDS)

# The default album name of a slice that cannot name itself after a selector — a folder
# name like any other, so it comes from the catalog and follows `language:`. `product`
# reuses the `products` folder of the city layout: the album gathered by hand and the
# folder the plan builds must not be two differently named things.
ALBUM_FOLDER_KEYS = {
    "animal": "animals",
    "product": "products",
    "screenshot": "screenshots",
    "meme": "memes",
    "blurred": "blurred",
    "eyes_closed": "eyes_closed",
    "low_resolution": "low_resolution",
}

# F124: THE rule for "is there an animal in this frame", written down once. The user's
# verdict (`manual_pet`) outranks the model's, and COALESCE keeps the automatic answer
# where no manual row exists. It is applied WHEN READ, never when written — `junk`
# recomputes `frame_quality` from scratch and knows nothing about `manual_pet`, which is
# why a mark survives a change of model, of prompts or of threshold.
#
# F137 takes the automatic half the same way. `frame_quality.pet` holds the label the last
# run wrote, with the thresholds that run had, and the thresholds are deliberately NOT
# part of `quality_prompt_fingerprint` (they are what the stored scores exist to be
# re-chosen with) — so a moved threshold left the database behind in silence: the live
# archive kept 966 animals selected at a 0.30 candidate gate long after the gate went back
# to 0.50, where the stored answers say 848. The label is therefore DERIVED here from
# `pet_score`, `pet_vlm` and the `detections` row of F154, against the config in force
# now. `frame_quality.pet` is still written and is still the column to grep by.
#
# Both joins are LEFT joins: a frame marked by hand need not have a `frame_quality` row.
#
# A SELECT of ids rather than a CTE, because it composes in two places — the album query
# already opens with the recursive `_CTE`, and the tab needs the rule inside a SELECT
# list. It binds no parameters, so it disturbs no positional ones around it.


def _sql_text(value: str) -> str:
    """One string literal for an interpolated expression, quotes doubled. These
    expressions bind no parameters, so the one value in them that comes from a config file
    — the detector's model name — must not be able to close the literal it sits in."""
    return "'" + value.replace("'", "''") + "'"


# F160: the animal classes a STORED box may carry, read off `detect.ANIMAL_LABELS` so a
# class added there moves both halves of the rule at once. The writer already stores
# nothing else; repeated here because this is where a label is READ, and a `person` box
# that reached the column somehow must not be able to become an animal.
_ANIMAL_LABELS_SQL = ",".join(_sql_text(label) for label in sorted(ANIMAL_LABELS))


def _detections_exists_sql(fq: str, model: str, extra: str = "") -> str:
    """`this frame has a row from THIS detector` — correlated by `frame_quality.file_id`.

    A subquery and not a join, so every caller of `animal_auto_sql` keeps the query it
    already had instead of remembering to LEFT JOIN a fourth table. Keyed by `model`, as
    `junk._DetectorPass._stored` keys incrementality: boxes from another detector are not
    this one's answer, and a frame holding them reads as one nobody has examined.
    """
    return ("EXISTS(SELECT 1 FROM detections ad"
            f" WHERE ad.file_id = {fq}.file_id AND ad.model = {_sql_text(model)}{extra})")


_BEST_BOX_LABEL = "json_extract(ad.boxes, '$[0][0]')"
_BEST_BOX_SCORE = "json_extract(ad.boxes, '$[0][1]')"


def _best_box_is_an_animal_sql(threshold: float) -> str:
    """Does the best stored box of this row count as an animal at `threshold`?

    `boxes` is JSON written by `detect.pack_boxes`, best box first, so `$[0]` IS the best
    one. Each guard is a way the SQL and Python spellings could otherwise disagree:

    * `json_valid` — `json_extract` RAISES on a column that is not JSON, and a broken row
      must cost the frame its answer, never the query (`detect.unpack_boxes` is as
      lenient);
    * the arity and the type of the score — SQLite orders TEXT ABOVE every number, so an
      unguarded `'x' >= 0.5` is TRUE and a garbled row would read as a confident animal;
    * the label — the boundary `_ANIMAL_LABELS_SQL` states.

    Nested CASE rather than a chain of ANDs: only the branch a WHEN selects is evaluated,
    while the planner may reorder the terms of an AND, and a guard that runs after the
    thing it guards is not a guard.
    """
    return ("CASE WHEN json_valid(ad.boxes) THEN CASE"
            " WHEN json_array_length(ad.boxes, '$[0]') = 6"
            " AND json_type(ad.boxes, '$[0][1]') IN ('integer','real')"
            f" THEN {_BEST_BOX_LABEL} IN ({_ANIMAL_LABELS_SQL})"
            f" AND {_BEST_BOX_SCORE} >= {float(threshold)!r} END END")


def _detector_tier_sql(fq: str, detector: DetectorSettings | None) -> str:
    """The detector's branch of the CASE, or nothing at all when it is switched off.

    Off means BYTE-FOR-BYTE the expression F137 shipped (the F145 rule, and why this
    returns a string rather than a branch that is false): a `detections` table left behind
    by a run that had the detector on must decide nothing.

    On, the branch is `detect.cascade_label` in SQL: a frame this detector EXAMINED is
    decided by what it found, in both directions — an animal found under a CLIP score too
    low to count is an animal (87% recall against 33%), and a frame CLIP called an animal
    with nothing detected on it stops being one.

    The BOXES are read and not the `label`/`score` columns — the F137 property applied to
    a third threshold. Those columns hold the best box above the threshold in force WHEN
    THE RUN HAPPENED; `boxes` holds everything above the storage floor, best first, so
    reading `$[0]` re-chooses `features.detector_threshold` with no new pass, exactly as
    `detect.best_animal` does over `unpack_boxes`.
    """
    if detector is None or not detector.enabled:
        return ""
    found = f" AND {_best_box_is_an_animal_sql(detector.threshold)}"
    return (f" WHEN {_detections_exists_sql(fq, detector.model)}"
            f" THEN {_detections_exists_sql(fq, detector.model, found)}")


def animal_auto_sql(features: FeaturesConfig, fq: str = "afq",
                    detector: DetectorSettings | None = None) -> str:
    """The AUTOMATIC half of the animal rule — the whole cascade as a SQL expression.

    `junk.pet_label` is the same rule in Python and is what the stage WRITES with; this is
    what every reader decides by. Two spellings on purpose: the stage labels one frame it
    has just scored, a reader answers "which files" over a whole index. THEY ARE ONE RULE
    AND THE SUITE PROVES IT ROW BY ROW — four sources decide this label (CLIP F122, the
    VLM F130, the user F124, the detector F154), and F160 found the fourth missing from
    this half: the stage ran, the answer was in the database, and no counter, tab or album
    moved. `tests/test_detector_reaches_the_screen.py` runs its cases through both.

    Precedence, highest first:

    * the VLM check outranks everything below it (0.95 and "a plush toy" is not an animal,
      0.35 and "alive" is) — a box detector cannot be asked that question at all, it calls
      a drawn cat a cat, which is the error F130 exists to remove;
    * then the detector, on the frames it examined — see `_detector_tier_sql`;
    * then `pet_score >= features.pet_threshold`, the rule that ran before any of this.

    A tier with nothing to say falls through to the next and NEVER to "no animal": a
    refusal is the fallback surviving, not a verdict.

    F137 adds the gate the VLM answer is read THROUGH — a stored answer counts only for a
    frame the current `features.pet_candidate_threshold` would still show the model, which
    is the replay F130 chose that threshold with. Without it the candidate threshold would
    be the one setting that still needed a run to take effect.

    `fq` is the alias of the `frame_quality` row in the caller's query; `detector` is
    `detect.detector_settings(cfg)`, and None reads as one switched off. Every branch is
    NULL-safe: a frame with no row at all is not an animal, which is what the LEFT JOIN
    needs rather than a NULL COALESCE would swallow.
    """
    return (f"CASE WHEN {fq}.pet_vlm IS NOT NULL"
            f" AND {fq}.pet_score >= {float(features.pet_candidate_threshold)!r}"
            f" THEN {fq}.pet_vlm = '{PET_VLM_REAL}'"
            f"{_detector_tier_sql(fq, detector)}"
            f" ELSE COALESCE({fq}.pet_score >= {float(features.pet_threshold)!r}, 0) END")


def animal_ids_sql(features: FeaturesConfig,
                   detector: DetectorSettings | None = None) -> str:
    """The ids of the animal slice — the whole rule, manual verdict included."""
    return f"""SELECT af.id FROM files af
    LEFT JOIN frame_quality afq ON afq.file_id = af.id
    LEFT JOIN manual_pet amp ON amp.file_id = af.id
    WHERE COALESCE(amp.is_animal, {animal_auto_sql(features, detector=detector)})"""

# F139: the same idea as animal_ids_sql for the quality slices — the membership rule
# written ONCE, in terms of `f` (files), `fq` (frame_quality) and `mc` (media_class), read
# by the album here and by the "Review" workspace in ui.py. The decision in these slices
# is taken by eye, on what was shown, so the chip, the list and the album must be one set.
#
# Photographs only (F120: sharpness and open eyes mean nothing on a screenshot or a
# receipt — and neither does a pixel count on a receipt, which is small on purpose),
# canonical and readable. Only the FROM and the naming condition vary by kind.
QUALITY_FROM = ("FROM files f JOIN frame_quality fq ON fq.file_id = f.id "
                "JOIN media_class mc ON mc.file_id = f.id")

# F150: the low-resolution slice joins NO `frame_quality`, and that is the feature and not
# an optimization. Its rule is `files.width * files.height`, filled by the indexer for
# every photograph, so requiring a `frame_quality` row would make the one signal that
# needs no measurement depend on a measurement having been taken.
LOW_RESOLUTION_FROM = "FROM files f JOIN media_class mc ON mc.file_id = f.id"

QUALITY_POPULATION = "mc.verdict = 'photo' AND f.dup_of IS NULL AND f.error IS NULL"

# The first two are `IS NOT NULL` and never a comparison against a stored verdict: NULL
# means "not measured", and a frame nobody looked at must not be shown as an answer. F179
# put the eyes on that footing too — the slice used to read `fq.eyes_open = 0`, the answer
# a VLM gave about 135 frames before the question was retired at 60% precision and 9%
# recall. It is now `eye_openness`, geometry over the eye contour, decided by a WINDOW
# read at query time rather than a verdict frozen in by the last run's threshold.
#
# `low_resolution`: `width > 0 AND height > 0` excludes both dimensions the index never
# learned (NULL — unknown, not few) and a zero from a broken header, either of which would
# sort to the very top of the list as the smallest picture in the collection.
# `media_type <> 'video'` is the boundary written where it can be tested — today the
# `media_class` join also excludes video, and that is the kind of accident not to rely on.
_QUALITY_MEMBER = {
    "blurred": "fq.sharpness IS NOT NULL",
    "eyes_closed": "fq.eye_openness IS NOT NULL",
    "low_resolution": ("f.media_type <> 'video' AND f.width > 0 AND f.height > 0 "
                       "AND f.width * f.height < ?"),
}


def quality_slice_from(kind: str) -> str:
    """The FROM one quality slice is selected over — `f`, `mc` and, where needed, `fq`."""
    return LOW_RESOLUTION_FROM if kind == "low_resolution" else QUALITY_FROM



def quality_slice_where(kind: str, features: FeaturesConfig, *,
                        beyond: bool = False) -> tuple[str, list[object]]:
    """The WHERE of one quality slice + its parameters, against `quality_slice_from`.

    Every number comes off `features:` and nothing else, so a threshold a person edits
    moves the list, its counter and its album together with nothing re-run in between.

    `beyond` is the workspace's "show more": the blurred list opens to
    `features.blur_review_max` and the closed-eyes list to `features.eye_openness_max`
    (F179). A window is a prefix of the same ordering, so continuing past it neither
    repeats a frame nor skips one. An album is ALWAYS gathered inside the window
    (`plan_album` never passes `beyond`) — the button collects what was SHOWN, and past
    the window sit thousands of frames nobody has looked at.

    F157: for the blurred slice that window is the DEPTH OF THE FIRST PAGE and nothing
    else. Membership is `fq.sharpness IS NOT NULL`, every measured photograph in the
    ranking. On 300 hand-labelled frames a cutoff runs 29% precision at 12% recall (90) to
    12% at 82% (700) — precision falls slowly, recall climbs quickly, which is what makes
    a threshold the wrong instrument and a list the right one.

    Both windows are `< the number` on scales with nothing in common (a variance in the
    hundreds, a ratio under one) because SMALLER is the interesting end of each.

    F150: `low_resolution` binds `features.low_resolution_mp`, converted from megapixels
    here — the config speaks the unit on a camera, the column holds what the index wrote.
    It is NOT under `beyond`: there the ceiling IS the membership rule.
    """
    where = f"{QUALITY_POPULATION} AND {_QUALITY_MEMBER[kind]}"
    params: list[object] = []
    if kind == "low_resolution":
        params.append(float(features.low_resolution_mp) * 1_000_000)
    elif kind == "blurred" and not beyond:
        where += " AND fq.sharpness < ?"
        params.append(float(features.blur_review_max))
    elif kind == "eyes_closed" and not beyond:
        where += " AND fq.eye_openness < ?"
        params.append(float(features.eye_openness_max))
    return where, params

# --- F152: the face slices — three questions the `faces` table already answers ------
#
# On a hand-labelled sample of 200 frames, 27.5% held people and 22% held children: the
# largest populations of the archive, larger than animals, products and screenshots
# together. The signal has been on disk since phase 3 — 12 952 real faces over 7 341
# photographs — and it is precise BY CONSTRUCTION: a detector either found a box on this
# frame or it did not, which is what separates these three from a query album.
#
# THE TRAP, and why `_REAL_FACE` exists: a `faces` row with `bbox = '[]'` is not a face,
# it is the marker "this file was processed and had none". On the live collection 24 195
# files out of 24 196 carry one, so a predicate that forgets it turns "photographs with
# people" into "every photograph" (F125's trap).
# One tuple, two names: the album machinery needs the kinds above, the slice rules need
# them here, and two tuples of the same three strings drift when a fourth appears.
FACE_SLICES = FACE_ALBUM_KINDS

_REAL_FACE = "fa.bbox != '[]'"

# The area of a face box, in the pixels of the stored bbox `[x1, y1, x2, y2]`. abs()
# rather than a subtraction that trusts the order of the corners: a negative share would
# silently drop a frame instead of failing.
_FACE_AREA = ("abs(json_extract(fa.bbox, '$[2]') - json_extract(fa.bbox, '$[0]')) * "
              "abs(json_extract(fa.bbox, '$[3]') - json_extract(fa.bbox, '$[1]'))")


def face_slice_ids_sql(cfg: Config, slice_: str) -> tuple[str, list[object]]:
    """The file ids of one face slice, as a SELECT plus its parameters.

    The `ANIMAL_IDS_SQL` arrangement, except that two of the three rules read a number out
    of `features:`, so this returns bound parameters rather than a constant string. Every
    consumer goes through it: two spellings of "a photograph with a person on it" would be
    two different collections the day one was edited.

    Each SELECT returns ONE row per file (`GROUP BY fa.file_id`), so it composes both as
    `f.id IN (…)` and as a subquery something counts.

    people   — at least one real face. Nothing else: the question is "is there a person
               in this frame", not "who is it" (that is the cluster slice, untouched).
    group    — `features.group_photo_faces` faces or more, counted on the same rows.
    portrait — exactly one face, and it covers at least `features.portrait_face_share` of
               the frame. Pure geometry out of the box and `files.width/height`; a frame
               whose dimensions the index never learned is not in the slice, because the
               share cannot be computed for it and guessing it would be an invention.
    """
    if slice_ == "people":
        return (f"SELECT fa.file_id FROM faces fa WHERE {_REAL_FACE} "
                "GROUP BY fa.file_id", [])
    if slice_ == "group":
        return (f"""SELECT fa.file_id FROM faces fa WHERE {_REAL_FACE}
                    GROUP BY fa.file_id HAVING COUNT(*) >= ?""",
                [int(cfg.features.group_photo_faces)])
    if slice_ == "portrait":
        # MAX() over a group of one row is that row's value, and it is spelled that way
        # on purpose: a bare `fa.bbox` in HAVING would mean the same thing here only
        # because COUNT(*) = 1 holds, which is too much to ask a reader to notice.
        return (f"""SELECT fa.file_id FROM faces fa
                        JOIN files ff ON ff.id = fa.file_id
                    WHERE {_REAL_FACE} AND ff.width > 0 AND ff.height > 0
                    GROUP BY fa.file_id
                    HAVING COUNT(*) = 1
                       AND MAX({_FACE_AREA}) >= ? * ff.width * ff.height""",
                [float(cfg.features.portrait_face_share)])
    raise ValueError(f"unknown face slice {slice_!r}; allowed: {', '.join(FACE_SLICES)}")


# The default album folder of each face slice — a folder name like the animal one, so it
# follows `language:` (F118) rather than the language the code was written in.
_FACE_ALBUM_FOLDER = {"people": "people", "group": "group_photos",
                      "portrait": "portraits"}


@dataclass
class AlbumPlanItem:
    file_id: int
    src: Path
    dst: Path
    persons: list[str]     # labels of all named people on the file (for the move check)
    # Kept for every kind: the block on `move` is about who is in the frame, not about
    # what selected it — an animal photo with two named people is as ambiguous to carry
    # off as a person album's.
    multi_person: bool     # len(persons) >= 2 — with mode='move' such a file is blocked
    already_copied: bool = False   # F97: the album already holds this exact file


@dataclass
class AlbumReport:
    kind: str               # person | event | animal
    selector: str            # as passed by the caller (person name / event name|id;
    #                          empty and ignored for animal)
    album_name: str          # the final folder name (before _sanitize)
    dest: Path               # dest/<album_name> (already resolved)
    mode: str                # link | copy | move
    plan: list[AlbumPlanItem] = field(default_factory=list)
    batch_id: int | None = None
    transferred: int = 0
    failed: int = 0
    blocked_multi: int = 0   # mode='move': files skipped due to multi-membership
    # F97: the same `_resolve_dst` rule as the city layout, on purpose — an album has no
    # separate logic of its own.
    skipped_already_copied: int = 0


def _resolve_event_ids_and_name(conn: sqlite3.Connection, selector: str) -> tuple[list[int], str]:
    """selector -> the event id when it is a number that exists, else every id whose name
    matches by casefold. The second value is the name for the default album_name: the
    exact event name when the match is unambiguous, otherwise the selector itself.
    """
    if selector.isdigit():
        row = conn.execute(
            "SELECT id, name FROM events WHERE id = ?", (int(selector),)).fetchone()
        if row is not None:
            return [row["id"]], row["name"]
    rows = conn.execute(
        "SELECT id, name FROM events WHERE casefold(name) = casefold(?)", (selector,)).fetchall()
    if not rows:
        return [], selector
    names = {r["name"] for r in rows}
    name = next(iter(names)) if len(names) == 1 else selector
    return [r["id"] for r in rows], name


def plan_album(cfg: Config, conn: sqlite3.Connection, kind: str, selector: str,
               dest: Path, mode: str = "link",
               where: Sequence[str] | None = None, apply: bool = False,
               album_name: str | None = None,
               encoder: TextEncoder | None = None,
               file_ids: Sequence[int] | None = None) -> AlbumReport:
    """Build an album export plan; with apply=True materialize it (link/copy/move).

    The slice, by kind:

    person   — canonical files with a face in a cluster whose merged_into root (F31) has
               label==selector, by casefold.
    event    — the event_files of the event(s) the selector names or numbers.
    animal   — `animal_ids_sql`, the expression the web app's tab and counter also read.
    query    — the top `features.search_limit` photographs of the CLIP ranking for the
               words of the selector (F129); `encoder` lets a test hand in a fake.
    class    — `media_class.verdict = kind`, what the bucket's counter counts. A class in
               `vlm.exclude_classes` is REFUSED (F133): gathering somebody's passports
               into one folder in one click is what that key exists to prevent.
    quality  — the "Review" list of that name, inside its own window.
    face     — `face_slice_ids_sql`, a fact of the `faces` table that covers 77% of what a
               person would call a photo of people (measured).

    The selectorless kinds accept an empty selector and name their folder from the
    catalog. `where` is ANDed on top through parse_where; junk is NOT filtered (these are
    the person's photos), while errors and duplicates always are.

    F193: `file_ids` is the frames a person TICKED. It NARROWS — ANDed onto the membership
    condition, never substituted for it, so nothing sent past the interface can gather a
    file the slice does not hold or walk around a guard. `None` is the whole slice; an
    EMPTY list is refused, because "nobody ticked anything" and "this slice holds nothing"
    are different sentences and a folder of zero files states the second.

    dry-run (default) prints the plan and writes nothing; apply=True journals into
    move_batches/moves BEFORE each operation. mode='move' always warns — the file leaves
    the sort canon — and a frame with 2+ named people is NOT moved, whose album it is
    being ambiguous. F97: the same `_resolve_dst` as the city layout, so a file already in
    the album folder byte-for-byte is left alone.
    """
    if kind not in ALBUM_KINDS:
        raise ValueError(f"unknown album kind {kind!r}; "
                         f"allowed are: {', '.join(ALBUM_KINDS)}")
    if mode not in ALBUM_MODES:
        raise ValueError(f"unknown album mode {mode!r}; "
                         f"allowed are: {', '.join(ALBUM_MODES)}")
    # F193: refused here as well as in the web route — this end answers the terminal,
    # that end answers with a status code the interface can caption.
    if file_ids is not None and not file_ids:
        raise ValueError("empty frame selection: not a single frame was chosen for "
                         "the album")
    # F118: this function printed Russian whatever `language:` said — plan_and_sort read
    # the language and plan_album never did.
    lang = i18n.normalize_lang(cfg.raw.get("language"))
    conn.create_function("casefold", 1, _sql_casefold, deterministic=True)

    subject_params: list[object]
    if kind == "person":
        resolved_name = selector
        subject_cond = ("f.id IN (SELECT file_id FROM _person_files "
                        "WHERE casefold(label) = casefold(?))")
        subject_params = [selector]
    elif kind == "animal":
        # F123/F124/F137/F160: the one shared rule, with every threshold and both
        # detector switches read off the config THIS call was handed — so a gather right
        # after an edit gathers what the tab is showing, nothing re-run in between.
        resolved_name = i18n.folder(ALBUM_FOLDER_KEYS["animal"], lang)
        subject_cond = f"f.id IN ({animal_ids_sql(cfg.features, detector_settings(cfg))})"
        subject_params = []
    elif kind in CLASS_ALBUM_KINDS:
        # F139/F133: the privacy guard is here and not in the web app — a button hidden
        # in the browser is not a rule.
        if kind in set(cfg.vlm.exclude_classes):
            raise ValueError(
                f"an album of class {kind!r} is forbidden: the class is listed in "
                f"vlm.exclude_classes")
        resolved_name = i18n.folder(ALBUM_FOLDER_KEYS[kind], lang)
        subject_cond = "f.id IN (SELECT file_id FROM media_class WHERE verdict = ?)"
        subject_params = [kind]
    elif kind in QUALITY_ALBUM_KINDS:
        # The inner query brings its own `f`/`fq`/`mc`, shadowing the outer `f` for the
        # length of an uncorrelated subquery; the outer WHERE still applies dup_of/error.
        resolved_name = i18n.folder(ALBUM_FOLDER_KEYS[kind], lang)
        quality_cond, quality_params = quality_slice_where(kind, cfg.features)
        subject_cond = (f"f.id IN (SELECT f.id {quality_slice_from(kind)} "
                        f"WHERE {quality_cond})")
        subject_params = list(quality_params)
    elif kind in FACE_ALBUM_KINDS:
        # F152: the marker row `bbox = '[]'` is excluded inside `face_slice_ids_sql` and
        # nowhere else, so the album, the slice panel and the counter agree on what a face
        # is.
        resolved_name = i18n.folder(_FACE_ALBUM_FOLDER[kind], lang)
        ids_sql, subject_params = face_slice_ids_sql(cfg, kind)
        subject_cond = f"f.id IN ({ids_sql})"
    elif kind == "query":
        # F129: the ranking runs FIRST and its ids are the slice. Interpolated rather than
        # bound because `features.search_limit` is user-set and SQLite caps bound
        # parameters; they come out of `files.id`, so int() is the whole sanitization.
        # `search_text` raises when there is nothing to rank, so a caller gets the reason
        # instead of an empty album.
        resolved_name = selector
        ids = [fid for fid, _score in search_text(cfg, conn, selector, encoder=encoder)]
        subject_cond = f"f.id IN ({','.join(str(int(i)) for i in ids)})" if ids else "0"
        subject_params = []
    else:
        event_ids, resolved_name = _resolve_event_ids_and_name(conn, selector)
        if event_ids:
            qmarks = ",".join("?" * len(event_ids))
            subject_cond = f"f.id IN (SELECT file_id FROM event_files WHERE event_id IN ({qmarks}))"
            subject_params = list(event_ids)
        else:
            subject_cond, subject_params = "0", []  # an intentionally empty slice, without IN ()

    where_cond, where_params = parse_where(where or [])
    full_cond = f"({subject_cond}) AND ({where_cond})"
    full_params: list[object] = [*subject_params, *where_params]
    if file_ids is not None:
        # Interpolated for the reason the `query` kind above interpolates its ranking: a
        # selection is as long as the person made it, and SQLite caps bound parameters.
        picked = ",".join(str(int(fid)) for fid in file_ids)
        full_cond += f" AND f.id IN ({picked})"

    rows = conn.execute(
        _CTE + f"""SELECT f.id, f.path, f.hash, f.hash_algo FROM files f
               LEFT JOIN places p ON p.file_id = f.id
               WHERE f.dup_of IS NULL AND f.error IS NULL AND {full_cond}
               ORDER BY f.path""", full_params).fetchall()

    final_name = album_name or resolved_name
    album_dir = Path(dest).resolve() / _sanitize(final_name)
    report = AlbumReport(kind=kind, selector=selector, album_name=final_name,
                         dest=album_dir, mode=mode)

    if not rows:
        print(f"album {kind} {selector!r}: "
              + i18n.cli_text("cli.album.empty", lang))
        return report

    persons_by_file = _load_persons(conn)
    if mode == "move":
        print(i18n.cli_text("cli.album.warn_move", lang))

    claimed: set[str] = set()
    for r in rows:
        src = Path(r["path"])
        persons = [label for label, _area in persons_by_file.get(r["id"], [])]
        dst, _in_place, already_copied = _resolve_dst(
            album_dir, src, claimed, r["hash"], r["hash_algo"])
        report.plan.append(AlbumPlanItem(file_id=r["id"], src=src, dst=dst,
                                         persons=persons, multi_person=len(persons) >= 2,
                                         already_copied=already_copied))

    if mode == "move":
        blocked = [it for it in report.plan if it.multi_person]
        if blocked:
            names = ", ".join(str(it.src) for it in blocked[:5])
            more = " …" if len(blocked) > 5 else ""
            print(i18n.cli_text("cli.album.warn_blocked_multi", lang,
                                n=len(blocked), names=names, more=more))

    print(f"album {kind} {selector!r}{' --apply' if apply else ' (dry-run)'} "
          f"[{mode}]: "
          + i18n.cli_text("cli.album.plan_counts", lang,
                          files=len(report.plan), dest=album_dir))

    if not apply:
        return report

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cur = conn.execute(
        "INSERT INTO move_batches (mode, dest_root, started_at, operation) VALUES (?, ?, ?, ?)",
        (f"album_{kind}", str(Path(dest).resolve()), now, mode))
    batch_id = cur.lastrowid
    conn.commit()
    assert batch_id is not None
    report.batch_id = batch_id

    for item in report.plan:
        if mode == "move" and item.multi_person:
            report.blocked_multi += 1
            continue
        if item.already_copied:
            report.skipped_already_copied += 1
            continue
        try:
            src_hash, _algo = file_hash(_fs(item.src))
        except OSError as exc:
            _log.warning("album: source unavailable, skipping: %s (%s)", item.src, exc)
            report.failed += 1
            continue
        cur = conn.execute(
            "INSERT INTO moves (batch_id, file_id, src, dst, hash, status) "
            "VALUES (?, ?, ?, ?, ?, 'planned')",
            (batch_id, item.file_id, str(item.src), str(item.dst), src_hash))
        move_id = cur.lastrowid
        _reserve_transfer(conn, move_id, item.src, mode == "copy")
        conn.commit()  # invariant: the journal is committed BEFORE the FS operation
        try:
            with _journal_copy(conn, move_id):
                _transfer(item.src, item.dst, src_hash,
                     copy=(mode == "copy"), link=(mode == "link"))
        except TransferError as exc:
            _log.warning("album: %s", exc)
            _failed_transfer(conn, move_id, item.dst)
            conn.commit()
            report.failed += 1
            continue
        conn.execute("UPDATE moves SET status = 'done' WHERE id = ?", (move_id,))
        if mode == "move":
            # like plan_and_sort: only a real move updates files.path;
            # link/copy leave the original canonical (files.path untouched).
            conn.execute("UPDATE files SET path = ? WHERE id = ?",
                         (str(item.dst), item.file_id))
        conn.commit()
        report.transferred += 1

    conn.execute(
        "UPDATE move_batches SET finished_at = ? WHERE id = ?",
        (datetime.now(timezone.utc).isoformat(timespec="seconds"), batch_id))
    conn.commit()
    return report
