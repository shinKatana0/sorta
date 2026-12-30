"""CLI. Typer if available; otherwise a minimal argparse fallback (for CI/sandboxes)."""
from __future__ import annotations

import dataclasses
import logging
import os
import shutil
import sqlite3
import stat
import sys
from contextlib import closing
from pathlib import Path
from typing import Callable

import numpy as np

try:
    import typer
except ImportError:  # pragma: no cover — a sandbox/CI without typer, see _argparse_main
    _TYPER_AVAILABLE = False
else:
    _TYPER_AVAILABLE = True

from . import __version__, exif, imaging, install, tiers, weights, wizard
from .config import Config, configure_logging, load_config, skipped_stage_notes
from .db import connect, reset_index
from .dedup import assign_duplicates, compute_phashes, near_duplicate_groups
from .diagnostics import (
    geo_data_health,
    gpu_health,
    memory_health,
    warn_if_geo_data_missing,
)
from .events import add_manual_event, build_events, rename_event
from .faces import (
    CLUSTER_PHASE_CLUSTER,
    CLUSTER_PHASE_INHERIT,
    CLUSTER_PHASE_READ,
    CLUSTER_PHASE_WRITE,
    detect_and_cluster,
    export_contact_sheet,
    label_cluster,
)
from .faces import merge as merge_clusters
from .geo import clear_geo_cache, geo_cache_size, resolve_places
from .i18n import Lang, normalize_lang
from .i18n import cli_text as _t
from .indexer import index as run_index
from .indexer import excludes_path, refresh_exif, save_excludes
from .junk import (
    CLASSIFY_PHASE_CLIP,
    CLASSIFY_PHASE_OCR,
    CLASSIFY_PHASE_PETS_VLM,
    CLASSIFY_PHASE_RESCUE_VLM,
    CLASSIFY_PHASE_VLM,
    CLASSIFY_PHASE_WRITE,
)
from .junk import classify as classify_junk
from .landmarks import Classifier, clip_classifier, detect_landmarks
from .naming import name_events, naming_settings
from .relocate import RelocateError, format_plan, relocate
from .progress import progress_task
from .runlog import default_log_path, log_environment, observe, stage_timer
from .search import (
    REASON_OTHER_MODEL,
    EmbeddingsMissing,
    file_paths,
    match_person,
    person_page,
    search_text,
)
from .sorter import SELECTORLESS_ALBUM_KINDS, plan_album, plan_and_sort
from .sorter import undo as undo_batch
# F217: the tier probe, which used to be defined here — see the block above
# `_MISSING_SHOWN`. `_WEIGHT_MARKERS`, `_distribution_name` and `_weights_cached` are the
# parts of it the suite reads through this module; noqa because ruff cannot see that a
# re-export is a use.
from .tiers import (  # noqa: F401
    TierState,
    _distribution_name,
    _tier_hint_key,
    _WEIGHT_MARKERS,
    _weights_cached,
    tier_states,
)


_log = logging.getLogger(__name__)


def _configure_runtime() -> None:
    """Process-wide setup that must happen before any ML import.

    Both of these are read at import time by the libraries they affect, so they
    cannot be moved next to the model code.
    """
    _ensure_utf8_console()
    from .offline import configure_model_offline

    configure_model_offline()


def _ensure_utf8_console() -> None:
    """The Windows console defaults to cp1251 — it does not encode characters like
    `->` arrows, `⚠`, or emoji in the output, which makes print/rich (incl. `--help`)
    crash with UnicodeEncodeError. We force UTF-8 at the CLI entry point (like
    scripts/check.py)."""
    for stream in (sys.stdout, sys.stderr):
        enc = getattr(stream, "encoding", None)
        if enc and enc.lower() != "utf-8":
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
            except (AttributeError, ValueError, OSError):  # pragma: no cover — environment without reconfigure
                pass


# --- F112: the output language ----------------------------------------------
# Every user-visible string here goes through `i18n.cli_text` (imported as `_t`) with the
# language of `cfg.language`; the checks that fire BEFORE the config is read use
# `_lang_of` below.
#
# F114: the `--help` texts are in the same catalog. A `typer.Option(..., help=...)` runs
# at import, when nothing has read the config, so the interface is no longer built at
# import time either — `build_app(lang)` assembles it after `_startup_lang()` has peeked
# at argv for `--config`.

def _lang(cfg) -> Lang:
    """The output language of a command that already holds a loaded config."""
    return normalize_lang(getattr(cfg, "language", None))


def _lang_of(config_path: str) -> Lang:
    """The output language for a check that runs before the config is loaded. An
    unreadable config must not swallow the very message it was needed for, so any failure
    here falls back to the default language."""
    try:
        return _lang(load_config(config_path))
    except Exception:  # noqa: BLE001 — any unreadable config, the message still goes out
        return normalize_lang(None)


_DEFAULT_CONFIG = "config.yaml"


def _peek_config_path(argv: list[str]) -> str:
    """The value of `--config`/`-c` in a command line, without parsing it.

    F114: the help language comes out of the config and the config path out of the command
    line, which cannot be parsed yet because the parser is what is being built. So this
    only LOOKS — it consumes nothing, validates nothing and never raises, leaving whatever
    is wrong with the arguments to typer a moment later.

    Every spelling click accepts is recognised (`--config x`, `--config=x`, `-c x`, `-c=x`,
    `-cx`), a repeated flag keeps its LAST value as click does, and a bare `--` ends the
    scan, after which click sees only positional arguments.
    """
    path = _DEFAULT_CONFIG
    rest = list(argv)
    while rest:
        token = rest.pop(0)
        if token == "--":
            break
        if token in ("--config", "-c"):
            if rest:
                path = rest.pop(0)
        elif token.startswith("--config="):
            path = token[len("--config="):]
        elif token.startswith("-c="):
            path = token[len("-c="):]
        elif token.startswith("-c") and not token.startswith("--"):
            path = token[2:]
    return path


def _startup_lang(argv: list[str] | None = None) -> Lang:
    """The interface language, decided before anything has parsed the command line.

    `_lang_of` swallows every read error, so `--help` keeps working with no config at
    all and with a broken one — the person reading the help is precisely the one who
    has not set anything up yet.
    """
    return _lang_of(_peek_config_path(sys.argv[1:] if argv is None else list(argv)))


# --- Stage summaries (a single format for the standalone commands and the `run` pipeline) ----
# Each helper returns a ready summary string for a step (multi-line where needed).
# Used BOTH by the same-named command `_cmd_<step>` AND by the `_pipeline_steps`
# step, so the output does not diverge (backlog #9 / F20).

def _summarize_index(stats, dups: int, lang: Lang) -> str:
    return _t("cli.index.done", lang, added=stats.added, updated=stats.updated,
              skipped=stats.skipped, errors=stats.errors, dups=dups)


def _summarize_geo(stats, lang: Lang) -> str:
    return _t("cli.geo.done", lang, total=stats.total, exact_gps=stats.exact_gps,
              session_inferred=stats.session_inferred,
              trip_inferred=stats.trip_inferred,
              path_inferred=stats.path_inferred, unknown=stats.unknown)


def _summarize_landmarks(stats, lang: Lang) -> str:
    lines = [_t("cli.landmarks.done", lang, scanned=stats.scanned, matched=stats.matched)]
    for name, n in sorted(stats.by_landmark.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {name}: {n}")  # landmark names are data, not chrome
    return "\n".join(lines)


# F84: captions for the phases `cluster_faces` reports — the rich bar shows them in
# its description, so the `faces` step no longer goes silent for the whole of
# clustering. Keys: sorta.faces.CLUSTER_PHASE_*.
def _cluster_phase_labels(lang: Lang) -> dict[str, str]:
    return {
        CLUSTER_PHASE_READ: _t("cli.phase.cluster_read", lang),
        CLUSTER_PHASE_CLUSTER: _t("cli.phase.cluster_cluster", lang),
        CLUSTER_PHASE_INHERIT: _t("cli.phase.cluster_inherit", lang),
        CLUSTER_PHASE_WRITE: _t("cli.phase.cluster_write", lang),
    }


# F100: the same for the junk stage. Keys: sorta.junk.CLASSIFY_PHASE_*. The VLM one
# is the phase that matters here: with the deep tier on it is the long half of the
# stage AND the one that changes the denominator under the reader — the counter
# switches from every frame to the candidates of the gate (24 196 -> 7 896 on the
# live run of 2026-07-28). Without a caption the bar simply restarts at zero against
# a smaller number, which reads as a bar that lost its place rather than as a new
# kind of work. An unknown key is shown as-is by TaskProgress.phase, so a phase added
# later is never fatal here — it just goes unlabelled until someone names it.
def _junk_phase_labels(lang: Lang) -> dict[str, str]:
    return {
        CLASSIFY_PHASE_CLIP: _t("cli.phase.junk_clip", lang),
        CLASSIFY_PHASE_OCR: _t("cli.phase.junk_ocr", lang),
        CLASSIFY_PHASE_VLM: _t("cli.phase.junk_vlm", lang),
        # F205: the other two questions put to the same model, each under its own name.
        CLASSIFY_PHASE_PETS_VLM: _t("cli.phase.junk_pets_vlm", lang),
        CLASSIFY_PHASE_RESCUE_VLM: _t("cli.phase.junk_rescue_vlm", lang),
        CLASSIFY_PHASE_WRITE: _t("cli.phase.junk_write", lang),
    }


# F229: the one phase that belongs to no stage in particular — waiting for the weights.
# Any of the three CLIP stages can be the one that pays for the 1.6 GB (whichever asks
# first, F19), and while it does, its bar goes on counting frames it cannot possibly have
# processed. The key is a phase like the others so that the bar is relabelled through the
# channel that already exists, and taken back down the moment the download is over.
_DOWNLOAD_PHASE = "download"


def _download_phase_labels(lang: Lang) -> dict[str, str]:
    return {_DOWNLOAD_PHASE: _t("cli.download.waiting", lang)}


def _say_phase(progress: object | None, name: str | None) -> None:
    """Relabel the stage bar `progress` draws, when there is one to relabel (F229).

    Whatever the stage was handed: a rich bar in a terminal, a no-op object in a pipe, a
    plain callable in a test. Anything without a `phase` channel is left alone — the
    sentence has been printed either way, and a missing bar is not a reason to fail a
    download.
    """
    phase = getattr(progress, "phase", None)
    if callable(phase):
        phase(name)


def _summarize_faces(face_stats, cl_stats, lang: Lang) -> str:
    lines = [
        _t("cli.faces.detected", lang, files=face_stats.files_processed,
           faces=face_stats.faces_found, no_faces=face_stats.no_face_files,
           errors=face_stats.errors),
        _t("cli.faces.clusters", lang, clusters=cl_stats.clusters,
           clustered=cl_stats.faces - cl_stats.noise, noise=cl_stats.noise,
           labels_kept=cl_stats.labels_kept),
    ]
    if cl_stats.malformed:
        lines.append(_t("cli.faces.malformed", lang, n=cl_stats.malformed))
    return "\n".join(lines)


def _summarize_events(stats, lang: Lang) -> str:
    return _t("cli.events.done", lang, auto_events=stats.auto_events,
              auto_files=stats.auto_files, names_preserved=stats.names_preserved,
              manual_events=stats.manual_events, manual_files=stats.manual_files)


def _summarize_junk(stats, lang: Lang) -> str:
    kinds = ", ".join(f"{v}: {n}" for v, n in sorted(stats.by_verdict.items()))
    line = _t("cli.junk.done", lang, processed=stats.processed, total=stats.total,
              kinds=kinds)
    # F68: makes incrementality observable — on a repeat run with nothing new this
    # should account for everything and `processed` should be 0.
    if getattr(stats, "skipped_incremental", 0):
        line += _t("cli.junk.skipped_incremental", lang, n=stats.skipped_incremental)
    if getattr(stats, "vlm_candidates", 0):
        line += _t("cli.junk.vlm", lang, applied=stats.vlm_applied,
                   candidates=stats.vlm_candidates)
    return line


def _cmd_index(config_path: str, src: str | None = None) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    if src:  # a positional source overrides config sources for this run
        cfg.sources = [Path(src).resolve()]
    if not cfg.sources:
        raise ValueError(_t("cli.index.no_source", lang))
    from .recovery import processing
    with processing(Path(cfg.database)):
        with closing(connect(cfg.database)) as conn:
            with progress_task(_t("cli.progress.index", lang)) as cb:
                stats = run_index(cfg, conn, progress=lambda s: cb(s.scanned, None))
                dups = assign_duplicates(conn, cfg.dedup.canonical_strategy)
            print(_summarize_index(stats, dups, lang))


def _summarize_refresh(stats, lang: Lang) -> str:
    return _t("cli.refresh.done", lang, scanned=stats.scanned, updated=stats.updated,
              gps=stats.recovered_gps, dates=stats.recovered_date,
              empty=stats.still_empty, errors=stats.errors)


def _cmd_refresh_exif(config_path: str) -> None:
    """F71: re-read metadata of already-indexed files.

    A plain `index` skips them — `_needs_update` compares path+size+mtime and none of
    those changed, only the exiftool flag did.
    """
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    from .recovery import processing
    with processing(Path(cfg.database)):
        with closing(connect(cfg.database)) as conn:
            with stage_timer("refresh-exif") as stage, progress_task(
                    _t("cli.progress.refresh_exif", lang)) as cb:
                stats = refresh_exif(cfg, conn, progress=observe(stage, cb))
            print(_summarize_refresh(stats, lang))
            if stats.recovered_gps:
                print(_t("cli.refresh.rerun_geo", lang))


def _cmd_add_excludes(config_path: str, src: str | None, values: list[str]) -> None:
    """F81: persist --exclude-dir into the excludes file before indexing.

    Written rather than applied for this run only: the UI reads the same file, so a
    folder excluded from the CLI stays excluded in the web app, and the next run does
    not silently start scanning it again.
    """
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    root = Path(src).resolve() if src else (cfg.sources[0] if cfg.sources else None)
    if root is None:
        raise SystemExit(_t("cli.excludes.no_source", lang))
    path = excludes_path(cfg)
    accepted = save_excludes(path, root, values)
    print(_t("cli.excludes.saved", lang, root=root, values=", ".join(accepted) or "—"))
    print(_t("cli.excludes.file", lang, path=path))


def _cmd_geo(config_path: str) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    from .recovery import processing
    with processing(Path(cfg.database)):
        with closing(connect(cfg.database)) as conn:
            with progress_task(_t("cli.progress.geo", lang)) as cb:
                stats = resolve_places(cfg, conn, progress=cb)
            print(_summarize_geo(stats, lang))


def _cmd_faces(config_path: str, rescan: bool = False, limit: int | None = None) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    from .recovery import processing
    with processing(Path(cfg.database)):
        with closing(connect(cfg.database)) as conn:
            title = _t("cli.progress.faces_rescan" if rescan else "cli.progress.faces", lang)
            with progress_task(title, phase_labels=_cluster_phase_labels(lang)) as cb:
                face_stats, cl_stats = detect_and_cluster(cfg, conn, progress=cb,
                                                          rescan=rescan, limit=limit)
            print(_summarize_faces(face_stats, cl_stats, lang))


def _cmd_landmarks(config_path: str) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    from .recovery import processing
    with processing(Path(cfg.database)):
        with closing(connect(cfg.database)) as conn:
            with progress_task(_t("cli.progress.landmarks", lang),
                               phase_labels=_download_phase_labels(lang)) as cb:
                # F222: through the announcing factory, so this command says what it downloads
                # too. Still lazy — a run with no unknown places builds no model and prints no
                # sentence about one.
                stats = detect_landmarks(
                    cfg, conn, classifier=_LazySharedClassifier(
                        lambda: _build_clip(cfg, "landmarks", cb)), progress=cb)
            print(_summarize_landmarks(stats, lang))


def _cmd_phash(config_path: str) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    from .recovery import processing
    with processing(Path(cfg.database)):
        with closing(connect(cfg.database)) as conn:
            with progress_task(_t("cli.progress.phash", lang)) as cb:
                n = compute_phashes(cfg, conn, progress=cb)
            print(_t("cli.phash.done", lang, n=n))


def _quality_overrides(cfg, *, pets: bool | None = None):
    """F127: the frame-quality knobs of ONE run, from flags instead of config.yaml.

    The F50 principle of `--deep`/`--geo`: a copy of the config for this run, never a
    write to the file. `None` means the flag was not passed and the config keeps deciding,
    which is what lets `--no-pets` switch OFF what `features.pets: true` switched on.
    """
    if pets is not None:
        cfg = dataclasses.replace(
            cfg, features=dataclasses.replace(cfg.features, pets=pets))
    return cfg


def _cmd_junk(config_path: str, *, pets: bool | None = None) -> None:
    cfg = _quality_overrides(load_config(config_path), pets=pets)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    from .recovery import processing
    with processing(Path(cfg.database)):
        with closing(connect(cfg.database)) as conn:
            with progress_task(_t("cli.progress.junk", lang),
                               phase_labels={**_junk_phase_labels(lang),
                                             **_download_phase_labels(lang)}) as cb:
                stats = classify_junk(cfg, conn, classifier=_LazySharedClassifier(
                    lambda: _build_clip(cfg, "junk", cb)), progress=cb)
            print(_summarize_junk(stats, lang))


def _cmd_classify(config_path: str) -> None:
    """F165: the verdicts alone — the half of the junk stage that runs before faces.

    No flags of its own: `--pets`, the one the `junk` command offers, belongs to the
    frame-quality cascade, and that cascade is precisely what this half does not run.
    """
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    from .recovery import processing
    with processing(Path(cfg.database)):
        with closing(connect(cfg.database)) as conn:
            with progress_task(_t("cli.progress.classify", lang),
                               phase_labels={**_junk_phase_labels(lang),
                                             **_download_phase_labels(lang)}) as cb:
                stats = classify_junk(cfg, conn, classifier=_LazySharedClassifier(
                    lambda: _build_clip(cfg, "classify", cb)), verdicts_only=True, progress=cb)
            print(_summarize_junk(stats, lang))


def _cmd_events(config_path: str) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    from .recovery import processing
    with processing(Path(cfg.database)):
        with closing(connect(cfg.database)) as conn:
            with progress_task(_t("cli.progress.events", lang)) as cb:
                stats = build_events(cfg, conn, progress=cb)
                name_events(cfg, conn)  # naming by the provider (template by default)
            print(_summarize_events(stats, lang))


# --- F222: a stage says what it is downloading, and why it could not ---------
#
# The report this comes from: "it hung on landmarks". Nothing had hung — 1.6 GB of CLIP
# weights were arriving over a slow line with not one character on screen, and the run
# then died on the verdicts with `<urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] ...>`,
# which names neither the model nor the stage nor what to do about it.
#
# Both halves live where the model is BUILT and not where the stage is called: a stage
# with nothing to do never reaches the factory and must not announce a download that will
# not happen. That is also why `faces` has no sentence here — its model is raised inside
# `sorta/faces.py` — and it gets a line in the run screen's summary instead, where its
# 400 MB is stated before anything starts.


def _build_clip(cfg, stage: str, progress: object | None = None) -> Classifier:
    """The CLIP classifier for `stage`, with the download said out loud on both sides.

    The failure is re-worded ONLY when the weights were missing before the attempt: a
    model already on disk that will not load failed for another reason, and dressing that
    up as a download problem sends a person to check a network that is fine.

    F225 shows how much has arrived — the same measurement the run screen and the wizard
    show. F229 puts the stage's own bar (`progress`) on the caption meanwhile, because the
    number it draws counts FRAMES and this stage has no model to process one with; the
    caption comes down when the download is over and the frames start from zero.
    """
    lang = _lang(cfg)
    pending = tiers.stage_downloads(stage)
    if not pending:
        return clip_classifier(naming_settings(cfg))
    print(tiers.download_notice(stage, pending, lang))
    print(_t("cli.download.waiting", lang))
    _say_phase(progress, _DOWNLOAD_PHASE)
    built: list[Classifier] = []
    try:
        failure = tiers.watch_download(
            lambda: built.append(clip_classifier(naming_settings(cfg))),
            lambda done: print(tiers.download_progress(pending, done, lang)))
    finally:
        _say_phase(progress, None)
    if failure is not None:
        _log.error("cli: the weights for stage %r were not downloaded", stage,
                   exc_info=failure)
        raise SystemExit(
            tiers.download_failure(stage, pending, lang, failure)) from failure
    return built[0]


class _LazySharedClassifier:
    """Builds the real CLIP classifier on the FIRST call and reuses it between landmarks
    and junk within one `run` (F19): their image features share the
    `CachingFeatureClassifier` cache, so each photo is decoded and encoded once for the
    whole run. Laziness preserves incrementality — a `run` with no new data never invokes
    the classifier and never loads the model."""

    def __init__(self, factory: Callable[[], Classifier]) -> None:
        self._factory = factory
        self._real: Classifier | None = None

    def __call__(self, paths: list[str], prompts: list[str]) -> np.ndarray:
        if self._real is None:
            self._real = self._factory()
        return self._real(paths, prompts)

    def features(self, paths: list[str]) -> list[np.ndarray | None]:
        """The CLIP vectors of the paths already scored — see `ui._LazyClassifierHolder`.

        F146: the junk stage looks for `features` on the object it was handed to decide
        whether it can fill `clip_embeddings`, so a wrapper that forwards `__call__` alone
        switches that half off without a word. Laziness is untouched — an unbuilt
        classifier has scored nothing, which is what None per path says.
        """
        features_of = getattr(self._real, "features", None)
        if not callable(features_of):
            return [None] * len(paths)
        return list(features_of(paths))


# F53/#39: faces and events are the heaviest steps and the basic scenario (cities +
# dupes) does not need them, so they are opt-in. `_pipeline_steps()` still builds the
# FULL list; the filtering is `_cmd_run`'s.
#
# F222: `landmarks` joins them and is the first a config file can decide
# (`features.landmarks`). It had no switch of any kind: it ran on every run, fetched
# 1.6 GB of CLIP weights the first time and produced 0.55% of the owner's places. The same
# mechanism as the other two, because a second way of skipping a stage is a second way of
# getting it wrong.
_OPTIONAL_STAGES = ("landmarks", "faces", "events")


def _pipeline_steps() -> list[tuple[str, object]]:
    """Full-analysis steps in dependency order: (name, fn(cfg, conn, cb)).

    Order matters: geo before landmarks (landmarks writes only unknown places),
    faces before junk (junk uses the face-presence signal). landmarks and junk share
    ONE lazy CLIP classifier (F19) — a shared image-feature cache for the whole run.

    F165: `classify` is the front half of `junk` — the verdicts — and runs before `faces`
    so that stage can skip the screenshots and the documents instead of detecting on them
    first. The back half stays after `faces`, because everything left in it reads the
    table that stage writes. Both halves share the classifier with `landmarks` (F19).
    """
    shared: dict[str, _LazySharedClassifier] = {}
    # F222: which stage asked last. Three of them share the classifier (F19) and whichever
    # gets there first builds it, so the sentence about the download has to name that one
    # rather than a stage picked at definition time.
    asked_by = {"stage": "landmarks"}

    # F229: and the bar that stage is drawing, for the same reason. Kept beside `asked_by`
    # rather than captured, because the factory is built once and asked from three stages.
    asked_by_bar: dict[str, object] = {"progress": None}

    def _clip(cfg, stage: str, progress: object | None = None) -> _LazySharedClassifier:
        asked_by["stage"] = stage
        asked_by_bar["progress"] = progress
        clf = shared.get("clip")
        if clf is None:
            clf = shared["clip"] = _LazySharedClassifier(
                lambda: _build_clip(cfg, asked_by["stage"], asked_by_bar["progress"]))
        return clf

    def _index(cfg, conn, cb) -> str:
        stats = run_index(cfg, conn, progress=lambda s: cb(s.scanned, None))
        dups = assign_duplicates(conn, cfg.dedup.canonical_strategy)
        return _summarize_index(stats, dups, _lang(cfg))

    def _geo(cfg, conn, cb) -> str:
        return _summarize_geo(resolve_places(cfg, conn, progress=cb), _lang(cfg))

    def _landmarks(cfg, conn, cb) -> str:
        return _summarize_landmarks(
            detect_landmarks(cfg, conn, classifier=_clip(cfg, "landmarks", cb),
                             progress=cb),
            _lang(cfg))

    def _faces(cfg, conn, cb) -> str:
        face_stats, cl_stats = detect_and_cluster(cfg, conn, progress=cb)
        return _summarize_faces(face_stats, cl_stats, _lang(cfg))

    def _events(cfg, conn, cb) -> str:
        stats = build_events(cfg, conn, progress=cb)
        name_events(cfg, conn)
        return _summarize_events(stats, _lang(cfg))

    def _classify(cfg, conn, cb) -> str:
        return _summarize_junk(
            classify_junk(cfg, conn, classifier=_clip(cfg, "classify", cb),
                          verdicts_only=True, progress=cb), _lang(cfg))

    def _junk(cfg, conn, cb) -> str:
        return _summarize_junk(
            classify_junk(cfg, conn, classifier=_clip(cfg, "junk", cb), progress=cb),
            _lang(cfg))

    return [
        ("index", _index),
        ("geo", _geo),
        ("landmarks", _landmarks),
        ("classify", _classify),
        ("faces", _faces),
        ("events", _events),
        ("junk", _junk),
    ]


def _print_low_memory_warning(lang: Lang) -> bool:
    """F237: one line before the run when there is little free memory. False — silence,
    which is also the answer on a machine whose free memory could not be read."""
    health = memory_health()
    if not health.low:
        return False
    print(_t("cli.run.low_memory", lang,
             free=wizard.human_size(health.available_mb or 0, lang),
             needed=wizard.human_size(health.needed_mb, lang)))
    return True


def _cmd_run(config_path: str, by: str | None = None, dest: str | None = None,
             deep: bool | None = None, geo: str | None = None,
             faces: bool = False, events: bool = False,
             src: str | None = None, pets: bool | None = None,
             landmarks: bool | None = None) -> None:
    """Overrides for THIS run, never written to config.yaml. `deep` -> `naming.vlm_enabled`
    and `geo` -> `geo.provider` (F50/#34); None means the config keeps deciding. `src`
    (F59) replaces config.sources for the run. `faces`/`events` (F53/#39) are opt-in steps,
    off by default, so a basic run builds index/geo/landmarks/classify/junk only. `pets`
    (F127) is an override of the frame-quality cascade rather than a stage.

    `landmarks` (F222) is an opt-in step with one difference: None means the config
    decides (`features.landmarks`), so the flag moves it in both directions and a file
    that switches the stage on keeps it running with no flag at all."""
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    log_environment()
    warn_if_geo_data_missing()  # F65: an unreadable geo base empties every place
    _print_low_memory_warning(lang)  # F237: nothing prints once the kernel steps in
    if src:  # an explicit source overrides config sources for this run
        cfg.sources = [Path(src).resolve()]
    if not cfg.sources:
        raise SystemExit(_t("cli.run.no_source", lang))
    if deep is not None:
        cfg = dataclasses.replace(cfg, naming=dataclasses.replace(cfg.naming, vlm_enabled=deep))
    if geo is not None:
        cfg = dataclasses.replace(cfg, geo=dataclasses.replace(cfg.geo, provider=geo))
    cfg = _quality_overrides(cfg, pets=pets)
    if landmarks is not None:
        cfg = dataclasses.replace(
            cfg, features=dataclasses.replace(cfg.features, landmarks=landmarks))
    from .recovery import processing
    with processing(Path(cfg.database)) as owner:
        conn = connect(cfg.database)
        try:
            enabled_optional = {"faces": faces, "events": events,
                                "landmarks": bool(cfg.features.landmarks)}
            steps = [(name, fn) for name, fn in _pipeline_steps()
                     if name not in _OPTIONAL_STAGES or enabled_optional[name]]
            for line in skipped_stage_notes(
                    cfg, [name for name in _OPTIONAL_STAGES if not enabled_optional[name]],
                    lang):
                print(line)
            for i, (name, fn) in enumerate(steps, 1):
                print(_t("cli.run.stage", lang, index=i, total=len(steps), name=name))
                # F69: the per-stage timing goes to the run log, so "which stage ate the
                # three hours" is answerable after the fact instead of by eye.
                # F100: one map for the whole pipeline — the keys of the two stages that
                # report phases do not overlap (cluster_* vs junk_*), and the loop does not
                # know which stage it is about to run.
                with stage_timer(name) as stage, progress_task(
                        name,
                        phase_labels={**_cluster_phase_labels(lang),
                                      **_junk_phase_labels(lang),
                                      **_download_phase_labels(lang)}) as cb:
                    # F166: the run log reads the same callback the bar does, so a stage
                    # with no phases of its own (index, geo, faces, ...) also says where it
                    # is while it runs instead of only where it ended.
                    summary = fn(cfg, conn, observe(stage, cb))  # type: ignore[operator]
                owner.check()
                for line in str(summary).splitlines():
                    print(f"  {line}")
            if by:
                plan_dest = Path(dest) if dest else None  # None -> in-place (source root)
                print(_t("cli.run.plan", lang, by=by, dest=dest or "in-place"))
                with progress_task(f"plan {by}") as cb:
                    plan_and_sort(cfg, conn, by, plan_dest, apply=False, progress=cb)
        finally:
            conn.close()
        print("\n" + _t("cli.run.finished", lang))


def _cmd_stats(config_path: str) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    with closing(connect(cfg.database)) as conn:
        q = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
        total = q("SELECT COUNT(*) FROM files WHERE error IS NULL")
        if not total:
            print(_t("cli.stats.empty", lang))
            return
        print(_t("cli.stats.files", lang, total=total,
                 errors=q("SELECT COUNT(*) FROM files WHERE error IS NOT NULL")))
        with_gps = q("SELECT COUNT(*) FROM files WHERE gps_lat IS NOT NULL")
        print(_t("cli.stats.gps", lang, n=with_gps, pct=with_gps * 100 // total))
        for src in ("exif", "filename", "mtime"):
            n = conn.execute("SELECT COUNT(*) FROM files WHERE taken_at_source = ?", (src,)).fetchone()[0]
            print(_t("cli.stats.date_source", lang, source=src, n=n, pct=n * 100 // total))
        print(_t("cli.stats.dupes", lang,
                 n=q("SELECT COUNT(*) FROM files WHERE dup_of IS NOT NULL")))
        places_total = q("SELECT COUNT(*) FROM places")
        if places_total:
            print(_t("cli.stats.geo_total", lang, n=places_total))
            for conf, n in conn.execute(
                "SELECT confidence, COUNT(*) FROM places GROUP BY confidence ORDER BY 2 DESC"
            ):
                print(_t("cli.stats.geo_confidence", lang, confidence=conf, n=n,
                         pct=n * 100 // places_total))
        n_faces = q("SELECT COUNT(*) FROM faces WHERE bbox != '[]'")
        if n_faces:
            n_clusters = q("SELECT COUNT(*) FROM face_clusters WHERE merged_into IS NULL")
            n_named = q("SELECT COUNT(*) FROM face_clusters "
                        "WHERE merged_into IS NULL AND label IS NOT NULL")
            print(_t("cli.stats.faces", lang, faces=n_faces, clusters=n_clusters,
                     named=n_named))


def _cmd_dupes(config_path: str, near: bool = False) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    with closing(connect(cfg.database)) as conn:
        if near:
            have_phash = conn.execute(
                "SELECT COUNT(*) FROM files WHERE phash IS NOT NULL").fetchone()[0]
            if not have_phash:
                print(_t("cli.dupes.no_phash", lang))
                return
            groups = near_duplicate_groups(conn, cfg.index.phash_max_distance)
            if not groups:
                print(_t("cli.dupes.near_none", lang))
                return
            for group in groups:
                print(_t("cli.dupes.near_group", lang, n=len(group)))
                for r in group:
                    print(_t("cli.dupes.near_item", lang, path=r["path"], size=r["size"]))
            print("\n" + _t("cli.dupes.near_total", lang, n=len(groups),
                            threshold=cfg.index.phash_max_distance))
            return
        rows = conn.execute(
            """SELECT c.path AS canon, f.path AS dup FROM files f
               JOIN files c ON f.dup_of = c.id ORDER BY c.path"""
        ).fetchall()
        if not rows:
            print(_t("cli.dupes.exact_none", lang))
            return
        for r in rows:
            print(_t("cli.dupes.exact_item", lang, dup=r["dup"], canon=r["canon"]))
        print("\n" + _t("cli.dupes.exact_total", lang, n=len(rows)))


def _stub(name: str, doc: str, lang: Lang):
    def cmd(*_a, **_k):
        print(_t("cli.stub.next_phase", lang, name=name, doc=doc))
        raise SystemExit(2)
    return cmd


# --- The rest of the command bodies -----------------------------------------
# What `build_app` registers with typer below is a thin shell: flags, arguments and
# their help. The work itself lives here, in functions that know nothing about the
# interface — which is also what keeps them callable from the argparse fallback.


# --- F216: which tiers this machine actually has ----------------------------
# `doctor` is the check screen the wizard calls (F211), and it answered everything about
# the install except what the install is MADE of. F217 moved the probe into
# `sorta/tiers.py`, because the web app says the same thing next to its checkbox and
# cannot import this module (typer, numpy and every stage come with it). What is imported
# below is that probe, unchanged; the names nothing here calls are re-exported because
# they are its own parts and the suite checks them where they are.

# How many names of a long list are printed before it turns into a count. The gpu tier
# names eight packages, and a `doctor` line that wraps three times is one nobody reads.
_MISSING_SHOWN = 4


# --- F213: what `uv tool install` leaves broken on a clean machine ----------
# There is no Linux installer, so `doctor` is the whole install experience there and the
# three things that go wrong are ANSWERED in words rather than in a guide nobody reads:
#
# * `sorta: command not found` — `uv tool install` writes into `~/.local/bin`, which a
#   default shell profile does not have on PATH. Whoever hits it cannot run `doctor` by
#   name either, so the line is for the one who reached it another way and it names the
#   directory and the command that fixes it;
# * no `exiftool` — the reader falls back to Pillow and stops reading HEIC/RAW/video
#   dates, GPS and orientation. It fails as an EMPTY result, never as an error, so
#   nothing else would ever say it;
# * a preview cache other local accounts can read. F210 creates it 0700 and refuses to
#   repair a directory that already exists (it is somebody else's), so a cache made
#   before that rule is still 0755 and this is the only place that can tell its owner.
#
# CUDA is the fourth case and is already answered by `gpu_health()` below.

# The permission bits that make the cache readable by another local account. Group and
# other, both, and any of them is enough: a shared group is exactly how a family machine
# is set up.
_CACHE_OPEN_TO_OTHERS = 0o077

# The install hint for `exiftool`, by the packaging a machine actually has. One command
# per platform and not a list of three — a person on Debian has no use for `winget`, and
# the point of the line is to be pasteable.
_EXIFTOOL_HINTS = {
    "win32": "cli.doctor.exiftool_windows",
    "darwin": "cli.doctor.exiftool_macos",
}
_EXIFTOOL_HINT_DEFAULT = "cli.doctor.exiftool_linux"


def _exiftool_hint_key(platform: str = sys.platform) -> str:
    """Which install line to print — everything that is not Windows or macOS is a Linux
    of some kind, and `apt`/`dnf`/`pacman` all package the same perl distribution."""
    return _EXIFTOOL_HINTS.get(platform, _EXIFTOOL_HINT_DEFAULT)


def _scripts_dir() -> Path:
    """Where THIS install puts its commands (`~/.local/bin`, `…\\Scripts`, a venv `bin`).

    `sysconfig` rather than the directory of `sys.executable`: on Windows a system python
    keeps its scripts one level down, and a directory named in an error message has to be
    the one a person can actually look into.
    """
    import sysconfig

    return Path(sysconfig.get_path("scripts"))


def _doctor_install_lines(lang: Lang, *, command: str | None, scripts: Path,
                          exiftool: str | None,
                          hint_key: str | None = None,
                          bundled: bool = False,
                          installed_python: str | None = None,
                          kind: str | None = None) -> list[str]:
    """The `sorta`-on-PATH and `exiftool` lines, in the state this machine has them.

    F226 added the two states an INSTALLED copy is in, both of which used to read as
    failures of a machine that had installed nothing: `exiftool` is on the disk
    (`bundled`), and the command is not on PATH because it never was supposed to be
    (`installed_python`). A checkout passes neither.

    F230: the repair for a command that is not on PATH is chosen by INSTALL KIND through
    `sorta.install`, not by whether the manifest named a python — `uv tool update-shell`
    fixes a `uv tool install` and nothing else. The exiftool line stays keyed by PLATFORM:
    which package manager installs it is a property of the operating system.
    """
    if kind is None:
        kind = install.install_kind()
    if command:
        lines = [_t("cli.doctor.command", lang, path=command)]
    elif kind == install.KIND_INSTALLED:
        lines = [_t("cli.doctor.command_installed", lang),
                 _t(install.advice_key("cli.doctor.command_hint", kind), lang,
                    path=installed_python or sys.executable)]
    else:
        lines = [_t("cli.doctor.command_missing", lang, path=scripts),
                 _t(install.advice_key("cli.doctor.command_hint", kind), lang)]
    if exiftool and bundled:
        lines.append(_t("cli.doctor.exiftool_bundled", lang, path=exiftool))
    elif exiftool:
        lines.append(_t("cli.doctor.exiftool", lang, path=exiftool))
    else:
        lines.append(_t("cli.doctor.exiftool_missing", lang))
        lines.append(_t(hint_key or _exiftool_hint_key(), lang))
    return lines


def _directory_mode(directory: Path) -> int | None:
    """The POSIX permission bits of `directory`, or None when there is no question —
    Windows (NTFS ignores them) and a directory that does not exist yet, which the first
    run will create 0700."""
    if os.name == "nt":
        return None
    try:
        return stat.S_IMODE(directory.stat().st_mode)
    except OSError:
        return None


def _doctor_cache_lines(lang: Lang, directory: Path, mode: int | None) -> list[str]:
    """A warning when the preview cache is not private to its owner — otherwise nothing,
    because the path is already printed above and "and it is fine" is noise on every
    healthy machine. Decoded photographs sit there, one of which may be a passport."""
    if mode is None or not mode & _CACHE_OPEN_TO_OTHERS:
        return []
    return [_t("cli.doctor.cache_open", lang, path=directory, mode=f"{mode:03o}")]


def _some_of(names: tuple[str, ...], limit: int = _MISSING_SHOWN) -> str:
    """A list of names for one line: the first few, then how many were left out."""
    if len(names) <= limit:
        return ", ".join(names)
    return ", ".join(names[:limit]) + f", +{len(names) - limit}"


def _doctor_tier_lines(lang: Lang, states: list[TierState], *,
                       kind: str | None = None) -> list[str]:
    """The tier block of `doctor` — one line per tier, and a way out if one is missing.

    F230: `kind` is the install this output is being read on, so the way out is the one
    that works here. Passed in rather than probed, because the command answers it once.
    """
    lines = [_t("cli.doctor.tiers", lang)]
    for state in states:
        tier = wizard.TIERS_BY_KEY[state.key]
        name = tier.name(lang)
        if state.missing_packages:
            lines.append(_t("cli.doctor.tier_absent", lang, name=name,
                            missing=_some_of(state.missing_packages)))
        elif state.missing_weights:
            lines.append(_t("cli.doctor.tier_weights", lang, name=name,
                            weights=_some_of(state.missing_weights),
                            size=wizard.human_size(tier.download_mb, lang)))
        else:
            lines.append(_t("cli.doctor.tier_ready", lang, name=name))
    if not all(state.ready for state in states):
        lines.append(_t(_tier_hint_key(kind), lang))
    return lines


def _cmd_doctor(config_path: str, states: list[TierState] | None = None) -> None:
    """F112: `--config` is here only for the output language — without a readable config
    the command still works and prints in the default one.

    F225: `states` is a probe somebody has already taken (the wizard's, which prints this
    block and then its own answer about the same tiers). Without it the two read the disk
    one after the other, and one output was caught saying both "ViT-L-14 downloads on the
    first run" and "already in place" about one machine.
    """
    lang = _lang_of(config_path)
    # F211: name the environment BEFORE the health lines. An installed copy ships its
    # own python and its own `uv`, and a shadowed PATH turns every later line into a
    # statement about the wrong installation.
    print(_t("cli.doctor.python", lang, path=sys.executable))
    # The manifest before PATH, as for exiftool below: an installed copy ships `uv.exe`
    # and the wizard installs tiers with it by absolute path, so "not on PATH" was true
    # and useless — said one line above an exiftool that names its shipped copy.
    manifest = install.load_manifest()
    shipped_uv = install.tool_path(manifest, "uv")
    uv_path = shipped_uv if shipped_uv and Path(shipped_uv).is_file() else shutil.which("uv")
    if uv_path and uv_path == shipped_uv:
        print(_t("cli.doctor.uv_bundled", lang, path=uv_path))
    elif uv_path:
        print(_t("cli.doctor.uv", lang, path=uv_path))
    else:
        print(_t("cli.doctor.uv_missing", lang))
    # F213: ...and the two things `uv tool install` leaves broken on a clean Linux
    # machine — the command it put somewhere PATH does not look, and the `exiftool` it
    # does not install at all.
    # F226: both of those answers are different on an installed copy, and both of them
    # used to be wrong there. The exiftool named is the one the READER will really use —
    # the same resolution, not a second lookup that can disagree with it — and the
    # manifest says whether that one came in the installer. The manifest is the one read
    # for the uv line above: two reads could answer differently about one install.
    exiftool = exif.resolve_exiftool(which=shutil.which, manifest=manifest)
    shipped = install.tool_path(manifest, "exiftool")
    # F230: one reading of the manifest, one answer about which install this is, handed to
    # every line below that names a command. A second probe here is how the doctor would
    # start disagreeing with itself inside one output.
    kind = install.install_kind(manifest)
    for line in _doctor_install_lines(
            lang, command=shutil.which("sorta"), scripts=_scripts_dir(),
            exiftool=exiftool, bundled=exiftool is not None and exiftool == shipped,
            installed_python=install.tool_path(manifest, "python"), kind=kind):
        print(line)
    # F216: ...and what the install is made of. The installer ships one tier and offers
    # four, so both the person who installed it by hand and the workflow that installs
    # it on a clean machine ask this first.
    for line in _doctor_tier_lines(lang, tier_states() if states is None else states,
                                   kind=kind):
        print(line)
    print(gpu_health(install_kind=kind).summary)
    # F65: the geo base failing to load is invisible at runtime (every coordinate just
    # resolves to an empty place), so the doctor has to state it outright.
    geo = geo_data_health()
    print(("" if geo.available else "⚠ ") + geo.summary)
    print(_t("cli.doctor.log", lang, path=default_log_path()))
    preview_dir = imaging.preview_dir()
    print(_t("cli.cache.preview_dir", lang, path=preview_dir)
          + ("" if imaging.preview_cache_enabled()
             else _t("cli.cache.preview_disabled", lang)))
    # F213: on Linux a cache created before F210 (or by hand) is world-readable, and
    # nothing else on this machine would ever mention it.
    for line in _doctor_cache_lines(lang, preview_dir, _directory_mode(preview_dir)):
        print(line)


def _cache_models(lang: Lang, *, clear: bool,
                  confirm: Callable[[str], None] | None) -> None:
    """F224: the model weights of the tier catalog, as this disk holds them.

    The list is printed BEFORE the question in both modes — «frees 1.9 GB» is an answer,
    «clear the cache» is a riddle. The question is injected as `_cmd_reset` injects it, so
    this stays callable where typer is not installed; None asks nothing, which is what
    `--yes` does and the only way the Windows uninstaller can call it.
    """
    found = weights.downloaded()
    if not found:
        print(_t("cli.cache.models_none", lang))
        return
    print(_t("cli.cache.models_header", lang))
    for entry in found:
        if entry.behind is not None:
            print(_t("cli.cache.models_behind_link", lang, weight=entry.weight,
                     path=entry.path, link=entry.behind))
        elif entry.link:
            print(_t("cli.cache.models_link", lang, weight=entry.weight,
                     path=entry.path))
        else:
            print(_t("cli.cache.models_entry", lang, weight=entry.weight,
                     path=entry.path, size_gb=entry.size / 1e9))
    total = weights.total_bytes(found)
    print(_t("cli.cache.models_total", lang, size_gb=total / 1e9))
    if not clear:
        return
    if confirm is not None:
        confirm(_t("cli.cache.models_confirm", lang, size_gb=total / 1e9))
    result = weights.remove(found)
    print(_t("cli.cache.models_cleared", lang, n=len(result.removed),
             size_gb=result.freed / 1e9))
    for entry in result.kept:
        print(_t("cli.cache.models_kept", lang, link=entry.behind, path=entry.path))
    for path, error in result.failed:
        print(_t("cli.cache.models_failed", lang, path=path, error=error))


def _cmd_relocate(config_path: str, old_prefix: str, new_prefix: str, *,
                  apply: bool = False) -> None:
    """F242: point the index at a moved collection, keeping every row id.

    A `RelocateError` becomes an exit, not a traceback — each one is a refusal to act on.
    """
    cfg = load_config(config_path)
    try:
        from contextlib import nullcontext

        from .recovery import writer
        with writer(Path(cfg.database)) if apply else nullcontext():
            plan = relocate(cfg.database, old_prefix, new_prefix, apply=apply)
    except RelocateError as exc:
        raise SystemExit(str(exc)) from exc
    print(format_plan(plan))


def _cmd_cache(config_path: str, *, clear: bool = False, clear_geo: bool = False,
               preview_max_gb: float | None = None, models: bool = False,
               clear_models: bool = False,
               confirm: Callable[[str], None] | None = None) -> None:
    # F224: the models are answered for BEFORE the config is loaded, and on purpose.
    # Nothing about a weight in a shared cache depends on config.yaml, while the person
    # this branch exists for is the one who is removing the program — quite possibly
    # with their settings already deleted, and always with the uninstaller running from
    # a directory nobody chose.
    if models or clear_models:
        _cache_models(_lang_of(config_path), clear=clear_models, confirm=confirm)
        if not (clear or clear_geo):
            return  # ...and `--clear`/`--clear-geo` alongside it still do their half
    # F127: the ceiling for this run, without editing `imaging.preview_cache_max_gb`.
    # The env variable IS the override: imaging.py is a leaf module the pool workers
    # call with a path and nothing else, so the config file seeds these variables and
    # only when they are not already set (config._apply_imaging_config) — an exported
    # variable wins over config.yaml, and so does the flag. `0` = no ceiling, as in the
    # config, and it has to be set rather than skipped: it is the value that switches a
    # configured ceiling OFF for this run.
    if preview_max_gb is not None:
        os.environ[imaging.ENV_PREVIEW_MAX_GB] = str(preview_max_gb)
    cfg = load_config(config_path)  # applies the imaging: section onto the env
    lang = _lang(cfg)
    directory = imaging.preview_dir()
    if clear_geo:
        from .recovery import writer
        with writer(Path(cfg.database)):
            conn = connect(cfg.database)
            try:
                removed = clear_geo_cache(conn)
            finally:
                conn.close()
        print(_t("cli.cache.geo_cleared", lang, n=removed))
    if clear:
        imaging.preview_cache_clear()
        print(_t("cli.cache.preview_cleared", lang, path=directory))
    if clear or clear_geo:
        return
    files, size = imaging.preview_cache_size()
    print(_t("cli.cache.preview_dir", lang, path=directory))
    print(_t("cli.cache.preview_stats", lang, files=files, size_gb=size / 1e9))
    # F117: a size means little without the bound it is measured against.
    limit_gb = imaging.preview_cache_max_gb()
    if limit_gb > 0:
        print(_t("cli.cache.preview_limit", lang, limit_gb=limit_gb,
                 percent=100.0 * size / (limit_gb * 1e9)))
    else:
        print(_t("cli.cache.preview_no_limit", lang))
    conn = connect(cfg.database)
    try:
        print(_t("cli.cache.geo_size", lang, n=geo_cache_size(conn)))
    finally:
        conn.close()


def _cmd_ui(config_path: str, port: int) -> None:
    """Bind without invoking any hardware diagnostics."""
    from .ui import serve as ui_serve
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    with closing(connect(cfg.database)) as conn:
        ui_serve(cfg, conn, port=port, config_path=config_path)


def _cmd_faces_label(config_path: str, cluster_id: int, name: str) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    from .recovery import processing
    with processing(Path(cfg.database)):
        with closing(connect(cfg.database)) as conn:
            root = label_cluster(conn, cluster_id, name)
        print(_t("cli.faces.labeled", _lang(cfg), cluster=root, name=name))


def _cmd_faces_merge(config_path: str, src_id: int, dst_id: int) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    from .recovery import processing
    with processing(Path(cfg.database)):
        with closing(connect(cfg.database)) as conn:
            root = merge_clusters(conn, src_id, dst_id)
        print(_t("cli.faces.merged", _lang(cfg), src=src_id, dst=root))


def _cmd_faces_sheet(config_path: str, cluster_id: int, out_html: Path) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    with closing(connect(cfg.database)) as conn:
        n = export_contact_sheet(conn, cluster_id, out_html)
    print(_t("cli.faces.sheet_done", _lang(cfg), n=n, path=out_html))


def _cmd_events_rename(config_path: str, event_id: int, name: str) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    from .recovery import processing
    with processing(Path(cfg.database)):
        with closing(connect(cfg.database)) as conn:
            rename_event(conn, event_id, name)
        print(_t("cli.events.renamed", _lang(cfg), event_id=event_id, name=name))


def _cmd_events_add(config_path: str, name: str, date_from: str,
                    date_to: str) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    from .recovery import processing
    with processing(Path(cfg.database)):
        with closing(connect(cfg.database)) as conn:
            eid = add_manual_event(conn, name, date_from, date_to)
        print(_t("cli.events.added", _lang(cfg), event_id=eid, name=name,
                 date_from=date_from, date_to=date_to))


def _cmd_sort(config_path: str, by: str, dest: Path | None = None, *,
              apply: bool = False, copy: bool = False,
              where: list[str] | None = None, thumbnails: bool = False,
              dedupe: bool = False, delete_worse_dupes: bool = False,
              exclude: list[str] | None = None) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    from .recovery import processing
    with processing(Path(cfg.database)):
        with closing(connect(cfg.database)) as conn:
            with progress_task(f"sort --by {by}") as cb:
                report = plan_and_sort(cfg, conn, by, dest, apply=apply, copy=copy,
                                       where=where or [],
                                       thumbnails=thumbnails, dedupe=dedupe,
                                       delete_worse_dupes=delete_worse_dupes,
                                       exclude=exclude or [], progress=cb)
            if apply:
                # Copy and move are two whole sentences, not one sentence with the verb
                # pasted in: the word order around the counts is not the same everywhere.
                extra = (_t("cli.sort.deleted_dupes", lang, n=report.deleted)
                         if report.deleted else "")
                print(_t("cli.sort.copied" if copy else "cli.sort.moved", lang,
                         moved=report.moved, in_place=report.skipped_in_place,
                         failed=report.failed, extra=extra))


def _search_unavailable(exc: EmbeddingsMissing, lang: Lang) -> str:
    """F129: why a search cannot run, in a sentence that says what to do about it.

    An empty result would read as "nothing matched", which is the one thing this state is
    not — and the two states need two different sentences: a table that was never filled is
    fixed by running the junk stage, a table full of another model's vectors by running it
    again after the model change (F128 recomputes them; it does not mix them in).
    """
    if exc.reason == REASON_OTHER_MODEL:
        return _t("cli.search.other_model", lang, model=exc.model, n=exc.total)
    return _t("cli.search.no_embeddings", lang)


def _print_person_frames(conn: sqlite3.Connection, cfg: Config, person: str, query: str,
                         lang: Lang, limit: int | None) -> None:
    """F189: the frames of a named person — a LIST, printed as one.

    No score column, and that is the visible difference from the ranking above: there is no
    number to read here, because every frame is in this list for the same reason. `--limit`
    stays what it is for the ranking — how many lines to print — except that here it cuts a
    list whose length is a fact, so the sentence under it says the whole count and not the
    number of lines.
    """
    page = person_page(conn, person,
                       limit=int(limit if limit is not None else cfg.features.search_page))
    paths = file_paths(conn, [file_id for file_id, _score in page.hits])
    for place, (file_id, _score) in enumerate(page.hits, page.offset + 1):
        print(f"{place:>4}. {paths.get(file_id, '')}")
    print(_t("cli.search.person_done", lang, name=person, n=page.total))
    # The other answer is still there, and the way to it is one flag: a name can be an
    # ordinary word, and finding the person must not cost the ability to find the word.
    print(_t("cli.search.person_words_hint", lang, query=query))


def _cmd_search(config_path: str, query: str, limit: int | None = None,
                words: bool = False) -> None:
    """F129: print the CLIP ranking for a query — paths and scores, best first.

    The scores are printed because this RANKS and does not classify: where a query runs
    out is a line only a human can see.

    F189: one query string, one behaviour, whichever entry point it was typed into, so
    this asks `search.match_person` first exactly as `GET /api/search` does. `--words` is
    the way back for a name that is also an ordinary word.
    """
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    if not query.strip():
        raise SystemExit(_t("cli.search.empty_query", lang))
    conn = connect(cfg.database)
    try:
        person = None if words else match_person(conn, query)
        if person is not None:
            _print_person_frames(conn, cfg, person, query, lang, limit)
            return
        try:
            from .recovery import computing
            with computing():
                hits = search_text(cfg, conn, query, limit=limit)
        except EmbeddingsMissing as exc:
            raise SystemExit(_search_unavailable(exc, lang)) from None
        paths = file_paths(conn, [file_id for file_id, _score in hits])
        for rank, (file_id, score) in enumerate(hits, 1):
            print(f"{rank:>4}. {score:.3f}  {paths.get(file_id, '')}")
        print(_t("cli.search.done", lang, n=len(hits), query=query))
    finally:
        conn.close()


def _cmd_album(config_path: str, kind: str, selector: str, dest: Path, *,
               copy: bool = False, move: bool = False,
               where: list[str] | None = None, name: str | None = None,
               apply: bool = False) -> None:
    mode = "move" if move else "copy" if copy else "link"
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    with closing(connect(cfg.database)) as conn:
        from .recovery import writer
        with writer(Path(cfg.database)), progress_task(f"album {kind} {selector}"):
            try:
                report = plan_album(cfg, conn, kind, selector, dest, mode=mode,
                                    where=where or [], apply=apply, album_name=name)
            except EmbeddingsMissing as exc:  # F129: only kind='query' can raise this
                raise SystemExit(_search_unavailable(exc, lang)) from None
        if apply:
            extra = (_t("cli.album.blocked_multi", lang, n=report.blocked_multi)
                     if report.blocked_multi else "")
            print(_t("cli.album.done", lang, name=report.album_name,
                     transferred=report.transferred, failed=report.failed, extra=extra))


def _cmd_reset(config_path: str, *, clear_geo: bool = False,
               confirm: Callable[[str], None] | None = None) -> None:
    """`confirm` is injected instead of called here: the question is typer's
    (`typer.confirm(..., abort=True)`), and this function has to stay callable where
    typer is not installed. None means nothing is asked — which is what `--yes` does.
    """
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    lang = _lang(cfg)
    if confirm is not None:
        confirm(_t("cli.reset.confirm", lang,
                   extra=_t("cli.reset.confirm_geo", lang) if clear_geo else ""))
    from .recovery import processing
    with processing(Path(cfg.database)):
        conn = connect(cfg.database)
        try:
            reset_index(conn, clear_geo=clear_geo)
        finally:
            conn.close()
        print(_t("cli.reset.done", lang,
                 extra=_t("cli.reset.done_geo", lang) if clear_geo else ""))


def _cmd_undo(config_path: str, batch: int | None = None) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)
    from .recovery import writer
    with writer(Path(cfg.database)), progress_task("undo") as cb:
        with closing(connect(cfg.database)) as conn:
            stats = undo_batch(conn, batch, progress=cb)
    print(_t("cli.undo.done", _lang(cfg), batch=stats.batch_id, undone=stats.undone,
             missing=stats.missing, failed=stats.failed, dirs=stats.dirs_removed))


# --- Typer interface (primary) ----------------------------------------------
# A factory instead of a module-level application (F114): the help of an option is written
# inside `typer.Option(...)`, which runs at import — too early to know the language. The
# bodies live in the `_cmd_*` functions above; what is left in each shell is the part that
# IS the interface, the flags and the checks that answer with `typer.BadParameter` before
# any work starts.


def build_app(lang: Lang) -> typer.Typer:
    """The whole command line, with every `--help` text in `lang`."""

    def h(key: str, **fields: object) -> str:
        return _t(key, lang, **fields)

    app = typer.Typer(help=h("cli.help.app", version=__version__))
    cfg_opt = typer.Option(_DEFAULT_CONFIG, "--config", "-c",
                           help=h("cli.help.opt.config"))
    # F127: the frame-quality flag is offered by two commands (`junk` and `run`) and is
    # one and the same override, so it is declared once. `None` by default — "as in
    # config.yaml" — which is what lets `--no-pets` turn OFF what the file turned on (an
    # option that defaulted to False could only ever add). F186 retired the other two
    # (`--quality`, `--quality-scope`) with the question they overrode.
    pets_opt = typer.Option(None, "--pets/--no-pets", help=h("cli.help.opt.pets"))

    @app.command(help=h("cli.help.index"))
    def index(
        src: str = typer.Argument(None, help=h("cli.help.index.src")),
        config: str = cfg_opt,
        refresh_exif: bool = typer.Option(
            False, "--refresh-exif", help=h("cli.help.index.refresh_exif")),
        exclude_dir: list[str] = typer.Option(
            None, "--exclude-dir", help=h("cli.help.index.exclude_dir")),
    ):
        if refresh_exif:
            _cmd_refresh_exif(config)
            return
        if exclude_dir:
            _cmd_add_excludes(config, src, exclude_dir)
        _cmd_index(config, src=src)

    @app.command(help=h("cli.help.stats"))
    def stats(config: str = cfg_opt):
        _cmd_stats(config)

    @app.command(help=h("cli.help.dupes"))
    def dupes(
        near: bool = typer.Option(False, "--near", help=h("cli.help.dupes.near")),
        config: str = cfg_opt,
    ):
        _cmd_dupes(config, near=near)

    @app.command(help=h("cli.help.geo"))
    def geo(config: str = cfg_opt):
        _cmd_geo(config)

    @app.command(help=h("cli.help.landmarks"))
    def landmarks(config: str = cfg_opt):
        _cmd_landmarks(config)

    @app.command(help=h("cli.help.phash"))
    def phash(config: str = cfg_opt):
        _cmd_phash(config)

    @app.command(help=h("cli.help.classify"))
    def classify(config: str = cfg_opt):
        _cmd_classify(config)

    @app.command(help=h("cli.help.junk"))
    def junk(
        pets: bool = pets_opt,
        config: str = cfg_opt,
    ):
        _cmd_junk(config, pets=pets)

    @app.command(help=h("cli.help.doctor"))
    def doctor(config: str = cfg_opt, full: bool = typer.Option(False, "--full"),
               as_json: bool = typer.Option(False, "--json")):
        if not (full or as_json):
            _cmd_doctor(config)
            return
        import json

        from .doctor import Job
        check = Job()
        check.start(full)
        try:
            check.thread.join()
        finally:
            check.close()
        result = check.snapshot()
        typer.echo(json.dumps(result["support"]) if as_json else "\n".join(
            f"{k}: {v}" for k, v in result["checks"].items()))
        if result["state"] != "done":
            raise typer.Exit(1)

    @app.command("cache", help=h("cli.help.cache"))
    def cache_cmd(
        clear: bool = typer.Option(False, "--clear", help=h("cli.help.cache.clear")),
        clear_geo: bool = typer.Option(
            False, "--clear-geo", help=h("cli.help.cache.clear_geo")),
        # F224: the model weights, listed and — after a question with "no" as its
        # default — removed. Here rather than under `reset` because they are a cache in
        # the only sense that matters: they come back by themselves, and nothing a
        # person decided is lost with them.
        models: bool = typer.Option(
            False, "--models", help=h("cli.help.cache.models")),
        clear_models: bool = typer.Option(
            False, "--clear-models", help=h("cli.help.cache.clear_models")),
        yes: bool = typer.Option(False, "--yes", "-y", help=h("cli.help.cache.yes")),
        preview_max_gb: float = typer.Option(
            None, "--preview-max-gb", min=0,
            help=h("cli.help.cache.preview_max_gb")),
        config: str = cfg_opt,
    ):
        def ask(text: str) -> None:
            typer.confirm(text, abort=True)  # aborts the command on "no"

        _cmd_cache(config, clear=clear, clear_geo=clear_geo,
                   preview_max_gb=preview_max_gb, models=models,
                   clear_models=clear_models, confirm=None if yes else ask)

    @app.command("relocate", help=h("cli.help.relocate"))
    def relocate_cmd(
        # `from` is a keyword, so the parameter cannot carry the flag's own name.
        from_: str = typer.Option(..., "--from", help=h("cli.help.relocate.from")),
        to: str = typer.Option(..., "--to", help=h("cli.help.relocate.to")),
        apply: bool = typer.Option(False, "--apply", help=h("cli.help.relocate.apply")),
        config: str = cfg_opt,
    ):
        _cmd_relocate(config, from_, to, apply=apply)

    @app.command(help=h("cli.help.ui"))
    def ui(port: int = typer.Option(8756, "--port", help=h("cli.help.ui.port")),
           config: str = cfg_opt):
        _cmd_ui(config, port)

    # A group's own help comes from `typer.Typer(help=...)`, which typer prefers over
    # anything its callback says — so the callbacks below carry no help of their own.
    faces_app = typer.Typer(help=h("cli.help.faces"))
    app.add_typer(faces_app, name="faces")

    @faces_app.callback(invoke_without_command=True)
    def faces_main(
        ctx: typer.Context,
        rescan: bool = typer.Option(
            False, "--rescan", help=h("cli.help.faces.rescan")),
        limit: int = typer.Option(None, "--limit", help=h("cli.help.faces.limit")),
        config: str = cfg_opt,
    ):
        if ctx.invoked_subcommand is not None:
            return
        if limit is not None and not rescan:
            raise typer.BadParameter(
                _t("cli.faces.limit_needs_rescan", _lang_of(config)))
        if limit is not None and limit <= 0:
            raise typer.BadParameter(_t("cli.faces.limit_positive", _lang_of(config)))
        _cmd_faces(config, rescan=rescan, limit=limit)

    @faces_app.command("label", help=h("cli.help.faces.label"))
    def faces_label(cluster_id: int, name: str, config: str = cfg_opt):
        _cmd_faces_label(config, cluster_id, name)

    @faces_app.command("merge", help=h("cli.help.faces.merge"))
    def faces_merge(src_id: int, dst_id: int, config: str = cfg_opt):
        _cmd_faces_merge(config, src_id, dst_id)

    @faces_app.command("sheet", help=h("cli.help.faces.sheet"))
    def faces_sheet(cluster_id: int, out_html: Path, config: str = cfg_opt):
        _cmd_faces_sheet(config, cluster_id, out_html)

    events_app = typer.Typer(help=h("cli.help.events"))
    app.add_typer(events_app, name="events")

    @events_app.callback(invoke_without_command=True)
    def events_main(ctx: typer.Context, config: str = cfg_opt):
        if ctx.invoked_subcommand is None:
            _cmd_events(config)

    @events_app.command("rename", help=h("cli.help.events.rename"))
    def events_rename(event_id: int, name: str, config: str = cfg_opt):
        _cmd_events_rename(config, event_id, name)

    @events_app.command("add", help=h("cli.help.events.add"))
    def events_add(name: str, date_from: str, date_to: str, config: str = cfg_opt):
        _cmd_events_add(config, name, date_from, date_to)

    @app.command(help=h("cli.help.sort"))
    def sort(
        by: str = typer.Option(..., help=h("cli.help.sort.by")),
        dest: Path = typer.Option(None, "--dest", help=h("cli.help.sort.dest")),
        apply: bool = typer.Option(False, "--apply", help=h("cli.help.sort.apply")),
        copy: bool = typer.Option(False, "--copy", help=h("cli.help.sort.copy")),
        where: list[str] = typer.Option(None, "--where", help=h("cli.help.sort.where")),
        thumbnails: bool = typer.Option(
            False, "--thumbnails", help=h("cli.help.sort.thumbnails")),
        dedupe: bool = typer.Option(False, "--dedupe", help=h("cli.help.sort.dedupe")),
        delete_worse_dupes: bool = typer.Option(
            False, "--delete-worse-dupes", help=h("cli.help.sort.delete_worse_dupes")),
        exclude: list[str] = typer.Option(
            None, "--exclude", help=h("cli.help.sort.exclude")),
        config: str = cfg_opt,
    ):
        _cmd_sort(config, by, dest, apply=apply, copy=copy, where=where,
                  thumbnails=thumbnails, dedupe=dedupe,
                  delete_worse_dupes=delete_worse_dupes, exclude=exclude)

    @app.command("search", help=h("cli.help.search"))
    def search_cmd(
        query: str = typer.Argument(..., help=h("cli.help.search.query")),
        limit: int = typer.Option(None, "--limit", min=1,
                                  help=h("cli.help.search.limit")),
        words: bool = typer.Option(False, "--words", help=h("cli.help.search.words")),
        config: str = cfg_opt,
    ):
        _cmd_search(config, query, limit=limit, words=words)

    @app.command(help=h("cli.help.album"))
    def album(
        kind: str = typer.Argument(..., help=h("cli.help.album.kind")),
        selector: str = typer.Argument(None, help=h("cli.help.album.selector")),
        dest: Path = typer.Option(..., "--dest", help=h("cli.help.album.dest")),
        copy: bool = typer.Option(False, "--copy", help=h("cli.help.album.copy")),
        move: bool = typer.Option(False, "--move", help=h("cli.help.album.move")),
        where: list[str] = typer.Option(
            None, "--where", help=h("cli.help.album.where")),
        name: str = typer.Option(None, "--name", help=h("cli.help.album.name")),
        apply: bool = typer.Option(False, "--apply", help=h("cli.help.album.apply")),
        config: str = cfg_opt,
    ):
        if copy and move:
            raise typer.BadParameter(
                _t("cli.album.copy_move_exclusive", _lang_of(config)))
        # F127: a slice with nothing to select INSIDE it takes no selector — the
        # collection has a single animal view, and since F139 a single products bucket
        # and a single blurred list — so there `sorta album <kind> --dest ...` is the
        # whole command. For a person and an event the selector is the subject itself —
        # and for a query (F129) it is the words — so a missing one has to be an error
        # here, said out loud, rather than an album quietly gathered from something else.
        # F152: the face slices join that list too, hence the shared constant — the rule
        # is a property of the kinds and belongs where they are declared.
        if kind not in SELECTORLESS_ALBUM_KINDS and not (selector or "").strip():
            raise typer.BadParameter(
                _t("cli.album.selector_required", _lang_of(config)))
        _cmd_album(config, kind, selector or "", dest, copy=copy, move=move,
                   where=where, name=name, apply=apply)

    @app.command(help=h("cli.help.reset"))
    def reset(
        yes: bool = typer.Option(False, "--yes", "-y", help=h("cli.help.reset.yes")),
        clear_geo: bool = typer.Option(
            False, "--clear-geo", help=h("cli.help.reset.clear_geo")),
        config: str = cfg_opt,
    ):
        def ask(text: str) -> None:
            typer.confirm(text, abort=True)  # aborts the command on "no"

        _cmd_reset(config, clear_geo=clear_geo, confirm=None if yes else ask)

    @app.command(help=h("cli.help.undo"))
    def undo(
        batch: int = typer.Option(None, "--batch", help=h("cli.help.undo.batch")),
        config: str = cfg_opt,
    ):
        _cmd_undo(config, batch)

    @app.command(help=h("cli.help.run"))
    def run(
        by: str = typer.Option(None, "--by", help=h("cli.help.run.by")),
        dest: Path = typer.Option(None, "--dest", help=h("cli.help.run.dest")),
        # F230: `{how}` is the way to GET the deep tier, and it is a different command on
        # each of the three installs — the help used to name `uv sync --extra vlm` to all
        # of them, which is a command for a checkout of the sources and nothing else.
        deep: bool = typer.Option(
            None, "--deep/--no-deep",
            help=h("cli.help.run.deep",
                   how=h(install.advice_key("cli.help.run.deep_how")))),
        geo: str = typer.Option(None, "--geo", help=h("cli.help.run.geo")),
        faces: bool = typer.Option(
            False, "--faces/--no-faces", help=h("cli.help.run.faces")),
        events: bool = typer.Option(
            False, "--events/--no-events", help=h("cli.help.run.events")),
        # F222: None and not False — the stage has a config key behind it, so the flag is
        # an override in both directions rather than the only way to switch it on.
        landmarks: bool = typer.Option(
            None, "--landmarks/--no-landmarks", help=h("cli.help.run.landmarks")),
        src: str = typer.Option(None, "--src", help=h("cli.help.run.src")),
        pets: bool = pets_opt,
        config: str = cfg_opt,
    ):
        if geo is not None and geo not in ("offline", "online"):
            raise typer.BadParameter(_t("cli.run.geo_choice", _lang_of(config)))
        _cmd_run(config, by=by, dest=str(dest) if dest else None, deep=deep, geo=geo,
                 faces=faces, events=events, src=src, pets=pets, landmarks=landmarks)

    return app


# --- The argparse fallback (no typer) ---------------------------------------
# Localized for the same reason as the interface above: help whose language depends on
# which packages happen to be installed is the least predictable kind there is (F114).

_FALLBACK_COMMANDS = ("index", "stats", "dupes", "geo", "phash", "landmarks", "classify",
                      "junk", "faces", "events", "run")


def _argparse_main(lang: Lang, argv: list[str] | None = None) -> None:
    import argparse
    parser = argparse.ArgumentParser(
        prog="sorta", description=_t("cli.help.app", lang, version=__version__))
    parser.add_argument("command", choices=list(_FALLBACK_COMMANDS),
                        help=_t("cli.help.fallback.command", lang))
    parser.add_argument("-c", "--config", default=_DEFAULT_CONFIG,
                        help=_t("cli.help.opt.config", lang))
    parser.add_argument("--near", action="store_true",
                        help=_t("cli.help.dupes.near", lang))
    args = parser.parse_args(argv)
    if args.command == "dupes":
        _cmd_dupes(args.config, near=args.near)
    else:
        {"index": _cmd_index, "stats": _cmd_stats, "geo": _cmd_geo, "phash": _cmd_phash,
         "landmarks": _cmd_landmarks, "classify": _cmd_classify, "junk": _cmd_junk,
         "faces": _cmd_faces, "events": _cmd_events,
         "run": _cmd_run}[args.command](args.config)


# The application the tests and the entry point reach for. Built at import, which in a
# `sorta ...` process is the same moment as `main()` — the argv it peeks at is the one
# the user typed.
app = build_app(_startup_lang()) if _TYPER_AVAILABLE else None


def main():
    if sys.argv[1:] == ["--version"]:
        print(__version__)
        return
    _configure_runtime()
    from .recovery import Busy, Interrupted
    try:
        if app is not None:
            app()
        else:
            _argparse_main(_startup_lang())
    except Busy:
        raise SystemExit(_t("cli.run.busy", _startup_lang())) from None
    except Interrupted:
        raise SystemExit(_t("cli.run.interrupted", _startup_lang())) from None


if __name__ == "__main__":
    main()
