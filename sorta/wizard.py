"""F211: the tiers of the installed program, and the wizard that offers them.

An installer carrying everything would be 12-15 GB of download — torch with the CUDA
wheels, Qwen2.5-VL-3B, ViT-L-14, XLM-RoBERTa, buffalo_l — and nobody installs that. The
product is already built in tiers, so the INSTALL lies on the same tiers: the base one
ships whole and works offline, everything else is offered here, once, with its real size
and its real benefit.

Three rules this module is careful about:

* **Refusing is a normal answer, never a dead end.** A person who says no to all of it
  keeps a working product — index, EXIF, geo, duplicates, sorting by city — and is told
  so in as many words. No button is left on screen that does nothing.
* **The check screen is `sorta doctor`.** It already answers what was found and what is
  missing, so the wizard CALLS it instead of growing a second one that will disagree with
  it by the next release.
* **A question is asked knowing the answer where the answer is knowable** (F230). The
  acceleration tier was offered to a machine with an RTX 4080 in the words a machine with
  no card got, defaulting to no, so its owner pressed Enter and stayed on the CPU profile
  for hours per run. The card is probed once (`accelerator`), and what it says decides
  whether the tier is offered, which way Enter goes, and whether the sentence is about
  gigabytes or about a driver that has to be updated first.

The catalog is here and not in `packaging/` because it is read at RUN time: the wizard
ships inside the wheel and the packaging directory does not. `scripts/build_installer.py`
reads the same tuple, and a watchdog test pairs it with the extras of `pyproject.toml`.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

from . import i18n, launch

if TYPE_CHECKING:  # `sorta.tiers` imports THIS module, so the probe is imported lazily
    from .diagnostics import NvidiaCard
    from .tiers import TierState

# --- what the installer left behind -------------------------------------------------
# The build writes this file next to the program; the wizard reads it to know what was
# actually shipped (the exiftool decision, where `uv` and the environment's python are).
# Absent — this is a checkout rather than an install, and every answer below is probed
# instead of assumed.
MANIFEST_NAME = "sorta-install.json"
ENV_MANIFEST = "SORTA_INSTALL_MANIFEST"
# Paths inside the manifest are RELATIVE to it, and this key remembers the directory it
# was read from. The build cannot know where a person will install the program, and
# rewriting a JSON file from an installer script to teach it its own address can fail.
MANIFEST_ROOT = "root"
# How far up from the running interpreter to look for it: the install layout is
# `{app}\python\python.exe` and the manifest sits at `{app}\sorta-install.json`.
_MANIFEST_LEVELS = 4

# What the person is told about metadata. The third answer has to be SAID: without
# exiftool the reader falls back to Pillow and HEIC/RAW/video metadata is not read, and
# nobody must be left guessing why the dates of their phone photographs are missing.
EXIFTOOL_BUNDLED = "bundled"
EXIFTOOL_ON_PATH = "on_path"
EXIFTOOL_ABSENT = "absent"

_CARRIAGE_RETURN = chr(13)
_ERASE_LINE = chr(27) + "[2K"

_SETUP_PREFIX = "cli.setup."


@dataclass(frozen=True)
class Tier:
    """One step of the install: what it adds, what it weighs, what it buys.

    `extras` are extras of `pyproject.toml`, the only part of a tier that is a command.
    `weights` are model files the stages download on first use, named and priced here
    because they are most of what a tier costs and a size nobody states is a size nobody
    agreed to. `index_url` is the CUDA profile's own package index, pinned by the suite.
    """

    key: str
    extras: tuple[str, ...] = ()
    weights: tuple[str, ...] = ()
    download_mb: int = 0
    optional: bool = True
    index_url: str | None = None
    # For a tier that REPLACES what the base one installed rather than adding to it.
    # Without it the CUDA profile is a no-op: `torch>=2.10.0` is already satisfied by the
    # CPU wheel sitting there, so a resolver has nothing to do and the card stays idle.
    reinstall: bool = False
    # F223: the tiers this one does not work WITHOUT. A field rather than an order in the
    # tuple, because order reads as "this one first, then that one" while what has to be
    # said is "without that one this does nothing": search by words encodes the pictures
    # with ViT-L-14 and the words with XLM-RoBERTa, so half of it lives in another tier.
    requires: tuple[str, ...] = ()
    # F223: what pressing Enter answers. Every tier defaults to no — nothing
    # multi-gigabyte should arrive because somebody wanted the screen gone — except one
    # the MAIN TASK needs: without the verdicts the screenshots, the documents and the
    # product shots ride into the city folders among the photographs.
    default_yes: bool = False
    # F225 took `preload` away from here (fetch the weights during the install, or leave
    # them to the first run). One tier of four carried it, so the other three answered
    # "yes, add it" and downloaded NOTHING — "in `sorta setup` I choose what to download,
    # and where is the download itself?" (the owner, 2026-08-08). A yes is a yes now.

    def name(self, lang: i18n.Lang) -> str:
        return i18n.cli_text(f"{_SETUP_PREFIX}tier.{self.key}.name", lang)

    def benefit(self, lang: i18n.Lang) -> str:
        return i18n.cli_text(f"{_SETUP_PREFIX}tier.{self.key}.benefit", lang)

    def without(self, lang: i18n.Lang) -> str:
        """What stays unavailable after a no — the other half of an honest question."""
        return i18n.cli_text(f"{_SETUP_PREFIX}tier.{self.key}.without", lang)


# The CUDA index of `pyproject.toml` ([[tool.uv.index]] name = "pytorch-cu130"). Repeated
# rather than parsed at run time — the installed program has no pyproject to read — and
# pinned to that file by a test, so the two cannot drift apart silently.
PYTORCH_CU130_INDEX = "https://download.pytorch.org/whl/cu130"

# The tiers, in the order the wizard offers them: what the layout itself needs first,
# then the optional ones from cheapest to the 7 GB one. `base` is not offered at all — it
# is what the installer already put on the disk, and it is in the list so that the extras
# it carries are accounted for.
TIERS: tuple[Tier, ...] = (
    # `cpu` and NOT `cpu,tray`: the tray icon is what the Windows shortcut starts, and
    # the installer carries it (`build_installer.base_install_command`) — but a machine
    # without pystray has a whole base tier all the same, and the server says so by
    # serving without an icon. Until 2026-08-09 the documented Linux install,
    # `uv tool install ".[cpu]"`, made `sorta doctor` report "Base tier: not installed"
    # over a missing icon.
    Tier("base", extras=("cpu",), optional=False),
    # F223: ViT-L-14 used to sit inside the tier below, named after ONE thing it buys, so
    # a person who did not want to search by words switched off the classification without
    # being told. Split by what each DOES: 1 631 MB every run needs against 1 397 MB only
    # search does, which the single 3.0 GB line could not say.
    Tier("vision", weights=("ViT-L-14",), download_mb=1600, default_yes=True),
    Tier("faces", weights=("buffalo_l",), download_mb=400),
    Tier("search", weights=("XLM-RoBERTa",), download_mb=1400, requires=("vision",)),
    # The one tier that replaces rather than adds: the CUDA builds take the place of the
    # CPU ones. `onnxruntime` and `onnxruntime-gpu` unpack into the SAME directory (the
    # F76 trap) and here the GPU build is written last, which is why the wizard ends by
    # pointing at `sorta doctor` — the thing that can tell.
    Tier("gpu", extras=("gpu",), download_mb=2500, index_url=PYTORCH_CU130_INDEX,
         reinstall=True),
    Tier("deep", extras=("vlm",), weights=("Qwen2.5-VL-3B",), download_mb=7000),
)

BASE_TIER = TIERS[0]
OPTIONAL_TIERS: tuple[Tier, ...] = tuple(tier for tier in TIERS if tier.optional)
TIERS_BY_KEY: dict[str, Tier] = {tier.key: tier for tier in TIERS}

# The one tier the wizard treats as a question about the HARDWARE, named here so nothing
# below has to match on a string (F230).
GPU_TIER_KEY = "gpu"

# F230: the way back from the one tier installed with `--reinstall`, which REPLACES the
# working CPU profile — before this, a machine where the CUDA stack turned out wrong had
# no way out but reinstalling the program. Deliberately NOT an entry of `TIERS`: the
# catalog is what a person is OFFERED, and a rollback shown to everybody who has no CUDA
# profile to roll back from is noise in the one screen that must not have any. It is
# reached by name, `sorta-setup --restore-cpu`, which the wizard prints the moment it
# changes the profile and `doctor` can send a person to.
CPU_PROFILE = Tier("cpu_profile", extras=("cpu",), optional=False, reinstall=True)

# The extras that are deliberately NOT part of any tier, and why. The watchdog test reads
# this together with the tiers above: every extra of `pyproject.toml` has to be in one
# list or the other, so an extra added to the project cannot quietly miss the installer.
NOT_SHIPPED: dict[str, str] = {
    "dev": "the quality-gate tools (ruff, mypy, pytest) — they are for a checkout of the "
           "sources, and an installed program has nothing to run them against.",
}

_YES_ANSWERS = frozenset({"y", "yes", "д", "да", "は", "はい", "h"})


def tier_keys() -> tuple[str, ...]:
    """Every tier key, including the base one — what `--tiers` accepts."""
    return tuple(tier.key for tier in TIERS)


def declared_extras() -> set[str]:
    """Every extra a tier installs, plus the ones deliberately left out."""
    return {extra for tier in TIERS for extra in tier.extras} | set(NOT_SHIPPED)


def in_catalog_order(keys: set[str]) -> tuple[Tier, ...]:
    """Those tiers, in the order the catalog states them."""
    return tuple(tier for tier in TIERS if tier.key in keys)


def with_requirements(accepted: Sequence[Tier], have: Sequence[str] = ()
                      ) -> tuple[tuple[Tier, ...], tuple[tuple[Tier, Tier], ...]]:
    """(what will be added, what pulled what in) — the tiers a yes implies.

    A requirement `have` already satisfies is added silently: naming a tier nothing will
    be downloaded for is noise. Everything else the caller SAYS — a wizard that quietly
    turns a 1.4 GB answer into a 3.0 GB one is the defect this exists against.
    """
    satisfied = {tier.key for tier in accepted} | set(have)
    chosen = {tier.key for tier in accepted}
    pulled: list[tuple[Tier, Tier]] = []
    queue = list(accepted)
    while queue:
        tier = queue.pop(0)
        for key in tier.requires:
            required = TIERS_BY_KEY.get(key)
            if required is None or key in satisfied:
                continue
            satisfied.add(key)
            chosen.add(key)
            pulled.append((tier, required))
            queue.append(required)
    return in_catalog_order(chosen), tuple(pulled)


def human_size(mb: int, lang: i18n.Lang) -> str:
    """A download size the way a person reads it — 400 MB, 3.0 GB."""
    if mb < 1000:
        return i18n.cli_text(f"{_SETUP_PREFIX}size_mb", lang, mb=mb)
    return i18n.cli_text(f"{_SETUP_PREFIX}size_gb", lang, gb=f"{mb / 1000:.1f}")


# --- what the installer wrote --------------------------------------------------------


def manifest_path(explicit: str | Path | None = None) -> Path | None:
    """Where the install manifest is, or None on a machine that has no install.

    Three answers in the order they can be trusted: what the caller passed, what the
    environment names (the installer sets it for the wizard it launches), and finally the
    directories above the running interpreter.
    """
    if explicit:
        candidate = Path(explicit)
        return candidate if candidate.is_file() else None
    from_env = os.environ.get(ENV_MANIFEST)
    if from_env:
        candidate = Path(from_env)
        return candidate if candidate.is_file() else None
    here = Path(sys.executable).resolve().parent
    for parent in (here, *list(here.parents)[:_MANIFEST_LEVELS]):
        candidate = parent / MANIFEST_NAME
        if candidate.is_file():
            return candidate
    return None


def load_manifest(explicit: str | Path | None = None) -> dict:
    """The manifest as a dict; an empty one when there is none or it is unreadable. A
    broken manifest may not stop the wizard — everything read out of it has a probe behind
    it, and a parse error is not what somebody running the setup came for."""
    path = manifest_path(explicit)
    if path is None:
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    payload.setdefault(MANIFEST_ROOT, str(path.parent))
    return payload


def manifest_path_of(manifest: dict, key: str) -> str | None:
    """A path out of the manifest, resolved against the directory it was read from."""
    value = manifest.get(key)
    if not value:
        return None
    text = str(value)
    root = manifest.get(MANIFEST_ROOT)
    # An absolute path is returned WORD FOR WORD: it was written by somebody who knew
    # where the thing is, and normalising it here would only make it harder to recognise.
    if Path(text).is_absolute() or not root:
        return text
    return str(Path(str(root)) / text)


def exiftool_state(manifest: dict, *,
                   which: Callable[[str], str | None] | None = None) -> str:
    """Bundled with the program, found on PATH, or absent — the three honest answers.
    `which` resolves at CALL time so a caller can answer for another machine."""
    if manifest.get("exiftool"):
        return EXIFTOOL_BUNDLED
    finder = shutil.which if which is None else which
    return EXIFTOOL_ON_PATH if finder("exiftool") else EXIFTOOL_ABSENT


def uv_binary(manifest: dict) -> str:
    """The `uv` that installs the tiers — the bundled one, or whatever is on PATH. One
    mechanism and not two: `uv` already resolves our extras, our conflicting cpu/gpu
    profiles and our indexes, and a second resolver would disagree within a month."""
    return manifest_path_of(manifest, "uv") or shutil.which("uv") or "uv"


def python_binary(manifest: dict) -> str:
    """The interpreter of the installed environment — the one a tier is installed into."""
    return manifest_path_of(manifest, "python") or sys.executable


def lib_directory(manifest: dict) -> str | None:
    """Where the packages live: `{app}\\lib`, installed with `uv pip install --target`.

    A plain tree and not a virtualenv, which is why the payload can simply be COPIED
    wherever a person installs it: a venv records the absolute path of the interpreter it
    was made from and a `--target` tree records nothing. `{app}\\python` finds it through
    one `.pth` file, and a tier added later has to land in the same place.
    """
    return manifest_path_of(manifest, "lib")


def tier_requirements(tier: Tier, *, distribution: str = "sorta") -> tuple[str, ...]:
    """The requirement strings of the tier's extras, read off the installed metadata.

    The single source stays `pyproject.toml` — this reads what the build put into the
    wheel from it — so a bound edited in the project reaches the wizard uncopied. A
    distribution that cannot be found yields nothing and the caller says so.
    """
    if not tier.extras:
        return ()
    try:
        from importlib.metadata import requires as _requires

        declared = _requires(distribution) or []
    except Exception:  # noqa: BLE001 — no metadata is an answer, not a crash
        return ()
    found: list[str] = []
    for line in declared:
        requirement, _, marker = line.partition(";")
        for extra in tier.extras:
            if f'extra == "{extra}"' in marker or f"extra == '{extra}'" in marker:
                found.append(requirement.strip())
                break
    return tuple(found)


def install_command(tier: Tier, requirements: Sequence[str], *,
                    uv: str, python: str, target: str | None = None) -> list[str]:
    """The command that adds a tier: `uv pip install` into the installed environment."""
    command = [uv, "pip", "install", "--python", python]
    if target:
        command += ["--target", target]
    if tier.reinstall:
        command.append("--reinstall")
    command += list(requirements)
    if tier.index_url:
        # An ADDITIONAL index, the way `[[tool.uv.index]]` of pyproject.toml states it:
        # torch comes from the CUDA one, everything else stays on PyPI. (`--index` and
        # not the deprecated `--extra-index-url`.)
        command += ["--index", tier.index_url]
    return command


def run_install(command: Sequence[str]) -> int:
    """Run an install command. Anything that goes wrong is an exit code, never a raise.

    A tier that will not install must leave the program exactly as it was — the base one
    keeps working, and the wizard says which tier failed and that it can be tried again.

    F228: through `launch.run`, which hides the child's window only when this process has
    no console. `sorta-setup` typed into a terminal keeps showing the output of `uv` there
    — it is the install log, and this is the one call of the four where hiding the window
    would be hiding something a person is reading.
    """
    try:
        if os.name == "nt" and "--target" in command:
            from .profiles import staged
            try:
                return staged(command)
            except Exception:
                return 1
        return int(launch.run(command, check=False).returncode)
    except OSError:  # no uv on this machine, no permission to run it
        return 1


# --- the screens ---------------------------------------------------------------------


def show_doctor(config_path: str, states: Sequence[TierState] | None = None) -> None:
    """The check screen, which IS `sorta doctor`.

    Imported inside the call: `sorta.cli` pulls in typer, numpy and every stage module,
    and a wizard printing two health lines should not pay that at import time.

    F225: `states` is the probe the wizard has ALREADY taken, so the two screens of one
    window cannot describe two machines. Probing one after the other let the owner's run
    of 2026-08-08 catch them disagreeing four lines apart — ViT-L-14 both "will be
    downloaded on the first run" and "already in place".
    """
    from .cli import _cmd_doctor

    _cmd_doctor(config_path, states=None if states is None else list(states))


def say_progress(text: str) -> None:
    """One line that rewrites itself, where there is a console to rewrite it on.

    Nine lines of "...0 MB of 1.6 GB so far" scrolling past a foreign progress bar is
    what the owner met on 2026-08-08. On a terminal the line is redrawn in place;
    anywhere else (a pipe, a log, a windowed launch) it is dropped: a rewritten line in
    a file is just the same line again.
    """
    stream = sys.stdout
    if stream is None or not getattr(stream, "isatty", lambda: False)():
        return
    try:
        # Carriage return, then "erase the line": a shorter number must not leave the
        # tail of a longer one standing behind it.
        stream.write(_CARRIAGE_RETURN + _ERASE_LINE + text)
        stream.flush()
    except (OSError, ValueError, UnicodeEncodeError):
        pass


def end_progress() -> None:
    """Close the rewritten line so the next sentence starts on one of its own."""
    stream = sys.stdout
    if stream is None or not getattr(stream, "isatty", lambda: False)():
        return
    try:
        stream.write(chr(10))
        stream.flush()
    except (OSError, ValueError):
        pass

@contextmanager
def quiet_downloads():
    """Silence what the download libraries say about themselves while we say it better.

    huggingface_hub draws its own bar (and hf_xet a second one, in chunks), and both
    interleave with the line above: one download reported by three counters, none of which
    agrees with the others. The nag about HF_TOKEN goes with them — nothing here can act
    on it, and it arrives once per file.
    """
    previous = {name: os.environ.get(name)
                for name in ("HF_HUB_DISABLE_PROGRESS_BARS", "HF_XET_HIGH_PERFORMANCE")}
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    http_logger = logging.getLogger("huggingface_hub.utils._http")
    was_disabled = http_logger.disabled
    http_logger.disabled = True
    try:
        yield
    finally:
        http_logger.disabled = was_disabled
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def say_console(text: str) -> None:
    """Print — on a console that may not encode every character of the catalog.

    The catalog is Russian, English and Japanese, and a Windows console runs on a legacy
    code page unless told otherwise (the installer's `-X utf8` is the real fix). Where it
    was not, the sentence must still APPEAR: losing the line about exiftool over an em
    dash would be the worst way to fail.
    """
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        try:
            print(text.encode(encoding, "replace").decode(encoding, "replace"))
        except (OSError, ValueError):
            pass
    except (OSError, ValueError):  # a closed stream under a windowed launcher
        pass


def ask_console(question: str, default: bool = False) -> bool:
    """One yes/no question. An empty answer is `default`; EOF is always a no.

    EOF answers no whatever the default is, and that is not an inconsistency: a closed
    stream means nobody is at this screen, and downloading the weights here is worth doing
    precisely because somebody is. Unwatched, the stage fetches them on its first run and
    says so (F222).
    """
    try:
        answer = input(f"{question} ")
    except (EOFError, OSError):
        return False
    stripped = answer.strip().lower()
    if not stripped:
        return default
    return stripped in _YES_ANSWERS


# --- F223/F225: the weights the wizard fetches while somebody is watching -------------
#
# The wizard used to install PACKAGES and leave every model file to the first run of the
# stage. The download happens anyway, and doing it here buys the two things a run cannot:
# somebody is at the screen, so a refusal can be explained on the spot, and the gigabytes
# do not arrive in the middle of a run that looks from outside exactly like a hang.
#
# Progress is not optional. 1.6 GB with no line on screen cost the owner an hour on
# 2026-08-07, and a line that never changed cost the same hour again on 2026-08-08. The
# measurement itself lives in `sorta/tiers.py`, because the run screen needs the same
# number; what stayed here is a console's sentences rather than a browser's.
#
# Past this many megabytes the wait is tens of minutes on an ordinary line, and a person
# is told so BEFORE the window goes quiet. 5 GB sits under the deep tier's 7 000 and far
# above every other tier, so the line belongs to the one tier that earns it.
SLOW_DOWNLOAD_MB = 5000
_MB = 1_000_000


def clip_weight_names(config_path: str = "config.yaml") -> tuple[str, str]:
    """The CLIP the classification stage will load: `(architecture, weights)`.

    Read out of the config rather than repeated, so a machine whose owner changed
    `naming.clip.model` preloads what that machine will really use. An unreadable config —
    the ordinary state of a fresh install — gives the defaults, which is what it will load.
    """
    from .config import NamingConfig, load_config

    naming = NamingConfig()
    try:
        naming = load_config(config_path).naming
    except Exception:  # noqa: BLE001 — an unreadable config still gets its weights
        pass
    return str(naming.clip_model), str(naming.clip_pretrained)


def search_weight_names(config_path: str = "config.yaml") -> tuple[str, str]:
    """The multilingual CLIP a search by words loads: `(architecture, weights)`.

    Off `features.search_model`, which spells the pair as `<architecture>/<weights>` —
    split here the way `junk.search_index_settings` splits it for the stage, and read
    from the config for the same reason `clip_weight_names` is: a machine whose owner
    chose another model must not have a different one downloaded into its cache.
    """
    from .config import FeaturesConfig, load_config

    features = FeaturesConfig()
    try:
        features = load_config(config_path).features
    except Exception:  # noqa: BLE001 — an unreadable config still gets its weights
        pass
    architecture, _, weights = str(features.search_model).partition("/")
    return architecture, weights


def vlm_model_name(config_path: str = "config.yaml") -> str:
    """The repository of the deep tier's model, as the config names it."""
    from .config import VlmConfig, load_config

    vlm = VlmConfig()
    try:
        vlm = load_config(config_path).vlm
    except Exception:  # noqa: BLE001 — an unreadable config still gets its weights
        pass
    return str(vlm.model)


def fetch_weights(tier: Tier, config_path: str = "config.yaml") -> None:
    """Download this tier's models, the way the stage that needs them would.

    Through open_clip and not through a hub call written here: the stage asks for the
    weights by an open_clip name (`ViT-L-14-quickgelu` / `openai`), open_clip decides
    which repository and which file that is, and a second answer to that question would
    fill the cache with something the stage then downloads again.
    """
    for weight in tier.weights:
        fetcher = _FETCHERS.get(weight)
        if fetcher is None:
            raise LookupError(f"{weight}: the wizard has no downloader for it")
        fetcher(config_path)


def _fetch_clip(config_path: str) -> None:  # pragma: no cover — 1.6 GB over the network
    import open_clip

    model, pretrained = clip_weight_names(config_path)
    open_clip.create_model_and_transforms(model, pretrained=pretrained, device="cpu")


def _fetch_search_clip(config_path: str) -> None:  # pragma: no cover — 1.4 GB, network
    import open_clip

    model, pretrained = search_weight_names(config_path)
    open_clip.create_model_and_transforms(model, pretrained=pretrained, device="cpu")


def _fetch_faces(config_path: str) -> None:  # pragma: no cover — 400 MB over the network
    """buffalo_l, through insightface, which downloads it while it builds the analysis.

    `allowed_modules` is the detection/recognition pair the stage itself asks for
    (`faces._ALLOWED_MODULES`); the pack arrives whole either way — it is one zip — and
    limiting the modules keeps this from loading five networks to fetch a file.

    Its own tqdm is swallowed: drawn in KB over a redrawn line, it interleaved with the
    megabyte line this wizard prints every five seconds. One download, one progress line.
    """
    import contextlib
    import io

    from insightface.app import FaceAnalysis

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        FaceAnalysis(name="buffalo_l", allowed_modules=["detection"],
                     providers=["CPUExecutionProvider"])


def _fetch_vlm(config_path: str) -> None:  # pragma: no cover — 7 GB over the network
    """Qwen2.5-VL, by the repository the config names.

    `snapshot_download` and not `from_pretrained`: the deep tier's model is 7 GB and
    building it would put all of that through RAM and a device to end up with the same
    files in the same cache. The name is the hub's own here (`Qwen/Qwen2.5-VL-3B-...`),
    so nothing is being guessed about which repository the stage will read.
    """
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=vlm_model_name(config_path))


# Every model the catalog names needs an entry here, and a test pins the two lists
# together — that guard is the one that would have stopped F225's third defect: three
# tiers of four had no downloader, so answering "yes, add it" to them printed a promise
# and fetched nothing.
_FETCHERS: dict[str, Callable[[str], None]] = {
    "ViT-L-14": _fetch_clip,
    "XLM-RoBERTa": _fetch_search_clip,
    "buffalo_l": _fetch_faces,
    "Qwen2.5-VL-3B": _fetch_vlm,
}


def download_weights(tier: Tier, lang: i18n.Lang, config_path: str = "config.yaml", *,
                     say: Callable[[str], None] = say_console,
                     fetch: Callable[[Tier, str], None] = fetch_weights,
                     measure: Callable[[], int] | None = None,
                     tick: float | None = None,
                     progress_say: Callable[[str], None] | None = None) -> bool:
    """Fetch the tier's weights now, saying how it goes. True when they are on disk.

    A refusal by the network is not an error of the install: everything else stays as it
    was, the product works, and the stage that wanted the model fetches it on its first
    run — which F222 announces before that run starts. So this returns False and the
    caller says what it means, instead of raising into a window that is about to close.

    F225: the loop that measures the progress is `tiers.watch_download` — the run screen
    shows the same number, and one measurement with two implementations is the thing this
    project keeps finding in its own defect reports.
    """
    from .tiers import PROGRESS_SECONDS, downloaded_bytes, watch_download

    if tier.download_mb >= SLOW_DOWNLOAD_MB:
        # The half hour of silence the owner would otherwise meet with no warning.
        say(i18n.cli_text(f"{_SETUP_PREFIX}weights_slow", lang,
                          size=human_size(tier.download_mb, lang)))
    say(i18n.cli_text(f"{_SETUP_PREFIX}weights_downloading", lang,
                      weights=", ".join(tier.weights),
                      size=human_size(tier.download_mb, lang)))

    # The progress line is the one thing that REPLACES itself, so it gets a channel of
    # its own — chosen HERE and not passed in: `download` is an injected callback, and a
    # new keyword on it breaks every double that stands in for it. Our own console gets
    # the line redrawn in place; anyone collecting lines (the suite, another screen) keeps
    # receiving them one by one through `say`.
    if progress_say is not None:
        tell_progress = progress_say
    elif say is say_console:
        tell_progress = say_progress
    else:
        tell_progress = say

    def progress(done: int) -> None:
        tell_progress(i18n.cli_text(f"{_SETUP_PREFIX}weights_progress", lang,
                                    done=human_size(done // _MB, lang),
                                    size=human_size(tier.download_mb, lang)))

    with quiet_downloads():
        error = watch_download(
            lambda: fetch(tier, config_path), progress,
            measure=downloaded_bytes if measure is None else measure,
            tick=PROGRESS_SECONDS if tick is None else tick)
    if tell_progress is say_progress:
        end_progress()
    if error is not None:
        say(i18n.cli_text(f"{_SETUP_PREFIX}weights_failed", lang,
                          weights=", ".join(tier.weights),
                          error=str(error).strip() or error.__class__.__name__))
        return False
    say(i18n.cli_text(f"{_SETUP_PREFIX}weights_ready", lang,
                      weights=", ".join(tier.weights),
                      size=human_size(tier.download_mb, lang)))
    return True


# --- F223: the window may not close over the answer it was opened for ------------------
#
# The owner started "Sorta setup" from the Start menu, chose the deep tier, and the window
# shut — not on an error, on the END: the last `input()` was the tier question, so `main`
# returned and Windows destroyed the console it had created, taking the summary with it. A
# refusal disappeared as fast as a success, which is why the certificate failure of F221
# stayed invisible as long as it did.
#
# Waiting is right only when the console is OURS: typed into a terminal, `sorta-setup` has
# to return to the prompt like any other command. What tells the two apart on Windows is
# the number of processes attached to the console — a window created for this one has one.


def owns_console(os_name: str = os.name) -> bool:
    """Would this console die with this process? Then the last screen has to be held.

    Anything unanswerable is a no, the safe direction: a wizard that pauses where it
    should not reads as a hang, while one that fails to pause loses a screen somebody can
    get back by running the setup again.
    """
    if os_name != "nt":
        return False
    try:
        import ctypes

        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return False
        buffer = (ctypes.c_uint32 * 8)()
        return int(windll.kernel32.GetConsoleProcessList(buffer, 8)) == 1
    except Exception:  # noqa: BLE001 — no console, no kernel32, no answer: do not wait
        return False


def hold_console(lang: i18n.Lang, *, say: Callable[[str], None] = say_console,
                 wait: Callable[[str], str] = input,
                 owns: Callable[[], bool] = owns_console) -> None:
    """Keep the window open until somebody has read it — when the window is ours."""
    if not owns():
        return
    say(i18n.cli_text(f"{_SETUP_PREFIX}press_enter", lang))
    try:
        wait("")
    except (EOFError, OSError, KeyboardInterrupt):
        pass


# --- F230: the acceleration tier, asked of a machine whose card is known ---------------
#
# Three answers, three different sentences, and the difference between them is the point:
# a card whose driver fits is offered with YES as the default and the cost of a refusal
# said in hours; a driver too old is named as such, with "update it" as the action, and
# the tier is NOT offered, because CUDA 13 wheels do not import on an older driver and
# those 2.5 GB would buy a traceback; and no card at all is said out loud rather than
# answered with a question nobody can act on.
#
# The knowledge always existed one module away — `diagnostics` runs `nvidia-smi` — it just
# never reached the question, so an RTX 4080 was offered what a machine with no card was.


def accelerator(probe: Callable[[], NvidiaCard] | None = None
                ) -> NvidiaCard:
    """What card this machine has — one `nvidia-smi` call, injectable, never raising. The
    import is inside the call for the reason every import here is: the wizard runs on a
    machine where torch may not be there yet."""
    from . import diagnostics

    return (probe or diagnostics.nvidia_card)()


def card_line(card: NvidiaCard, lang: i18n.Lang,
              tier: Tier | None = None) -> str:
    """What this machine's card means for the acceleration tier, in one sentence."""
    from . import diagnostics

    if not card.present:
        gpu = TIERS_BY_KEY[GPU_TIER_KEY] if tier is None else tier
        return i18n.cli_text(f"{_SETUP_PREFIX}card_absent", lang,
                             size=human_size(gpu.download_mb, lang))
    if card.driver_state == diagnostics.DRIVER_OLD:
        return i18n.cli_text(f"{_SETUP_PREFIX}card_driver_old", lang,
                             name=card.name or "NVIDIA", driver=card.driver or "?",
                             cuda=diagnostics.CUDA_MAJOR,
                             needed=diagnostics.MIN_DRIVER_MAJOR)
    return i18n.cli_text(f"{_SETUP_PREFIX}card_found", lang,
                         name=card.name or "NVIDIA",
                         driver=card.driver or "?")


def rerun_key() -> str:
    """Which "you can add a tier later" sentence is true for this install (F230).

    The module is imported inside the call, and only because half the functions here take
    a parameter called `install` (the command runner): a module of that name at the top
    would be shadowed in exactly the places somebody would expect to be able to use it.
    """
    from . import install

    return install.advice_key(f"{_SETUP_PREFIX}rerun")


def cpu_back_key() -> str:
    """Which way back to the CPU profile is true here — `--restore-cpu` or `uv sync`.

    In a checkout the profile is an extra of the project, and `restore_cpu` below would
    `uv pip install` into an environment the next `uv sync` rewrites.
    """
    from . import install

    return install.advice_key(f"{_SETUP_PREFIX}cpu_back")


def restore_cpu(lang: i18n.Lang, manifest: dict | None = None, *,
                say: Callable[[str], None] = say_console,
                install: Callable[[Sequence[str]], int] = run_install) -> int:
    """Put the CPU profile back — `sorta-setup --restore-cpu`. 0 when it is back.

    The mirror of the acceleration tier: the `cpu` extra with `--reinstall` (without it
    `uv` sees `torch>=2.10.0` satisfied by the CUDA wheel and does nothing) and no CUDA
    index, so the plain wheels take the place of the cu130 ones.
    """
    manifest = load_manifest() if manifest is None else manifest
    name = i18n.cli_text(f"{_SETUP_PREFIX}tier.{CPU_PROFILE.key}.name", lang)
    requirements = tier_requirements(CPU_PROFILE)
    if not requirements:
        # No package metadata to read — the same answer a tier gets in that state, for the
        # same reason: nothing was verified, so nothing is claimed.
        say(i18n.cli_text(f"{_SETUP_PREFIX}no_metadata", lang, name=name))
        return 1
    say(i18n.cli_text(f"{_SETUP_PREFIX}restoring_cpu", lang,
                      packages=" ".join(requirements)))
    code = install(install_command(CPU_PROFILE, requirements,
                                   uv=uv_binary(manifest),
                                   python=python_binary(manifest),
                                   target=lib_directory(manifest)))
    if code != 0:
        say(i18n.cli_text(f"{_SETUP_PREFIX}restore_cpu_failed", lang, status=code))
        return 1
    say(i18n.cli_text(f"{_SETUP_PREFIX}restored_cpu", lang))
    return 0


@dataclass
class Outcome:
    """What the wizard did, for the summary and for the exit code."""

    # `chosen` and not `installed`: a weights-only tier says yes to a download that
    # happens on the first run of its stage, and nothing is installed at this moment.
    chosen: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    # F223: what this machine already had. Neither chosen nor skipped — a person who
    # reinstalls over a full model cache is offered nothing to download twice.
    present: list[str] = field(default_factory=list)


def probe_tiers() -> list[TierState]:
    """What this machine has of each tier — the probe `sorta doctor` reads. Imported
    inside the call because `sorta.tiers` imports this module, which is the price of
    keeping the catalog where the wizard is."""
    from .tiers import tier_states

    return tier_states()


def run_setup(lang: i18n.Lang, *,
              manifest: dict | None = None,
              config_path: str = "config.yaml",
              chosen: Sequence[str] | None = None,
              tiers: Sequence[Tier] = OPTIONAL_TIERS,
              states: Sequence[TierState] | None = None,
              card: NvidiaCard | None = None,
              say: Callable[[str], None] = say_console,
              ask: Callable[[str, bool], bool] = ask_console,
              doctor: Callable[..., None] = show_doctor,
              install: Callable[[Sequence[str]], int] = run_install,
              download: Callable[..., bool] = download_weights) -> int:
    """The first-run wizard. Returns the exit code: 0 unless an install failed.

    `chosen` is the non-interactive form — the tier keys to add, `()` for none at all.
    With it None every optional tier is offered one by one, and the answer defaults to
    what the tier itself states (no, except for the one the layout needs).

    `card` is what `nvidia-smi` said (F230), probed once by `main` and handed in. None
    means nobody asked, and then the acceleration tier is offered as it was before F230:
    announcing "no NVIDIA card was found" without having looked would be this feature's
    own defect with the sign flipped.
    """
    manifest = load_manifest() if manifest is None else manifest
    say(i18n.cli_text(f"{_SETUP_PREFIX}title", lang))
    say(i18n.cli_text(f"{_SETUP_PREFIX}checking", lang))
    # F225: ONE probe, taken here and shown to both screens — a disk read twice a second
    # apart is a disk that can answer twice (see `show_doctor`).
    probed = list(probe_tiers() if states is None else states)
    doctor(config_path, probed)
    say(i18n.cli_text(f"{_SETUP_PREFIX}exiftool_{exiftool_state(manifest)}", lang))
    say(i18n.cli_text(f"{_SETUP_PREFIX}base_ready", lang))
    say(i18n.cli_text(f"{_SETUP_PREFIX}tiers_intro", lang))

    machine = {state.key: state for state in probed}
    outcome = Outcome()
    accepted: list[Tier] = []
    in_place: list[str] = []
    for tier in tiers:
        state = machine.get(tier.key)
        if state is not None and state.ready:
            # Already on the disk in full: offering it would offer a download of nothing,
            # which somebody reinstalling over a full cache would accept.
            in_place.append(tier.key)
            outcome.present.append(tier.name(lang))
            say(i18n.cli_text(f"{_SETUP_PREFIX}in_place", lang, name=tier.name(lang)))
            continue
        # F230: the hardware question comes before the offer. A card that cannot run these
        # wheels means the tier is not offered at all — 2.5 GB that will not import is a
        # download with a traceback at the end, not a choice — and the reason is said in
        # place of the question. True for `--tiers gpu` too, whoever asked for it.
        if tier.key == GPU_TIER_KEY and card is not None:
            say(card_line(card, lang, tier))
            if not card.usable:
                outcome.skipped.append(tier.name(lang))
                continue
        say(i18n.cli_text(f"{_SETUP_PREFIX}offer", lang, name=tier.name(lang),
                          size=human_size(tier.download_mb, lang),
                          benefit=tier.benefit(lang)))
        # A card that WILL work turns the answer round: Enter means yes, because a stray
        # Enter otherwise costs hours of every run on a machine with an idle GPU in it.
        default_yes = tier.default_yes or (tier.key == GPU_TIER_KEY
                                           and card is not None and card.usable)
        if tier.key == GPU_TIER_KEY and card is not None:
            say(i18n.cli_text(f"{_SETUP_PREFIX}card_refusal_cost", lang))
        if chosen is None:
            question = "question_yes" if default_yes else "question"
            wanted = ask(i18n.cli_text(f"{_SETUP_PREFIX}{question}", lang), default_yes)
        else:
            wanted = tier.key in chosen
        if wanted:
            accepted.append(tier)
        else:
            outcome.skipped.append(tier.name(lang))
            say(i18n.cli_text(f"{_SETUP_PREFIX}refused", lang, without=tier.without(lang)))

    # F223: a yes to a tier is a yes to what it does not work without — said out loud,
    # because a wizard that silently turns one answer into two downloads is the same
    # defect as a tier named after its contents, one screen further in.
    resolved, pulled = with_requirements(accepted, in_place)
    for dependent, required in pulled:
        say(i18n.cli_text(f"{_SETUP_PREFIX}requires", lang, name=dependent.name(lang),
                          required=required.name(lang)))
        if required.name(lang) in outcome.skipped:
            outcome.skipped.remove(required.name(lang))

    _add_tiers(resolved, lang, manifest, outcome, config_path=config_path, say=say,
               install=install, download=download)
    _summary(outcome, lang, say=say)
    return 1 if outcome.failed else 0


def _add_tiers(accepted: Sequence[Tier], lang: i18n.Lang, manifest: dict,
               outcome: Outcome, *, config_path: str = "config.yaml",
               say: Callable[[str], None],
               install: Callable[[Sequence[str]], int],
               download: Callable[..., bool] = download_weights) -> None:
    """Install what was said yes to — packages and weights, both HERE.

    F225: F223 had built the download for one tier of four, and the other three printed
    "it will arrive some time later" and closed, so "agree in the wizard and the rest is
    offline" held for a quarter of the catalog. A refusal by the network still leaves the
    install as it was: the tier goes to `skipped`, the exit code stays 0, and the stage
    fetches the model on its first run.
    """
    uv = uv_binary(manifest)
    python = python_binary(manifest)
    target = lib_directory(manifest)
    for tier in accepted:
        requirements = tier_requirements(tier)
        if tier.extras and not requirements:
            outcome.failed.append(tier.name(lang))
            say(i18n.cli_text(f"{_SETUP_PREFIX}no_metadata", lang, name=tier.name(lang)))
            continue
        if requirements:
            say(i18n.cli_text(f"{_SETUP_PREFIX}installing", lang, name=tier.name(lang),
                              packages=" ".join(requirements)))
            code = install(install_command(tier, requirements, uv=uv, python=python,
                                           target=target))
            if code != 0:
                outcome.failed.append(tier.name(lang))
                say(i18n.cli_text(f"{_SETUP_PREFIX}install_failed", lang,
                                  name=tier.name(lang), status=code))
                continue
        if tier.reinstall:
            # F230: this tier REPLACED the profile instead of adding to it, and which of
            # the two won is a question only `sorta doctor` can answer — `onnxruntime` and
            # `onnxruntime-gpu` unpack into one directory (F76), so "the install command
            # succeeded" is not the same statement as "the CUDA build is what got used".
            # The way back is named in the same breath, because this is the one moment a
            # person knows they might need it.
            say(i18n.cli_text(f"{_SETUP_PREFIX}profile_changed", lang))
            say(i18n.cli_text(cpu_back_key(), lang))
        if tier.weights:
            # The download happens HERE, at the screen, with progress — and a refusal by
            # the network leaves the install as it was rather than failing it.
            if not download(tier, lang, config_path, say=say):
                outcome.skipped.append(tier.name(lang))
                continue
        outcome.chosen.append(tier.name(lang))


def _summary(outcome: Outcome, lang: i18n.Lang, *, say: Callable[[str], None]) -> None:
    """The last screen: what happened, and that a no is not a dead end."""
    if outcome.chosen:
        say(i18n.cli_text(f"{_SETUP_PREFIX}added", lang, names=", ".join(outcome.chosen)))
    if outcome.present:
        say(i18n.cli_text(f"{_SETUP_PREFIX}already", lang,
                          names=", ".join(outcome.present)))
    if outcome.skipped:
        say(i18n.cli_text(f"{_SETUP_PREFIX}skipped", lang,
                          names=", ".join(outcome.skipped)))
    if not outcome.chosen and not outcome.present:
        # The whole point of the tiers, said out loud to the person who took none of
        # them: what is on this machine is a working product and not a stub.
        say(i18n.cli_text(f"{_SETUP_PREFIX}works_anyway", lang))
    say(i18n.cli_text(rerun_key(), lang))
    say(i18n.cli_text(f"{_SETUP_PREFIX}doctor_hint", lang))


# --- the entry point -----------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """The options of `sorta-setup`. Interactive by default; scriptable when asked."""
    parser = argparse.ArgumentParser(
        prog="sorta-setup",
        description="Sorta first-run setup: what is installed, and which tiers to add.")
    parser.add_argument("--config", "-c", default="config.yaml",
                        help="path to config.yaml (default: %(default)s) — the language "
                             "of this wizard is read from it")
    parser.add_argument("--lang", choices=("ru", "en", "ja"), default=None,
                        help="answer in this language instead of the configured one")
    parser.add_argument("--tiers", default=None,
                        help="add these tiers without asking: a comma-separated list of "
                             f"{', '.join(tier.key for tier in OPTIONAL_TIERS)}, "
                             "`all`, or `none`")
    parser.add_argument("--manifest", default=None,
                        help="path to " + MANIFEST_NAME + " (default: the one the "
                             "installer left next to the program)")
    # F230: the way back from the acceleration tier. It is a flag and not a tier of the
    # catalog for the reason written at `CPU_PROFILE`: nothing is OFFERED here, it is asked
    # for by name — and the wizard prints this command the moment it replaces the profile.
    parser.add_argument("--restore-cpu", action="store_true",
                        help="put the CPU profile back (undo the NVIDIA acceleration "
                             "tier) and ask nothing else")
    return parser


def selected_tiers(spec: str | None) -> tuple[str, ...] | None:
    """`--tiers` as a list of keys; None means "ask about each one".

    An unknown name is an error rather than a silent skip: a script that asked for a
    tier and got none would look exactly like a successful run.
    """
    if spec is None:
        return None
    wanted = [part.strip().lower() for part in spec.split(",") if part.strip()]
    if wanted == ["none"]:
        return ()
    if wanted == ["all"]:
        return tuple(tier.key for tier in OPTIONAL_TIERS)
    unknown = [name for name in wanted if name not in TIERS_BY_KEY]
    if unknown:
        raise ValueError(f"unknown tier(s): {', '.join(unknown)}")
    return tuple(wanted)


def language(config_path: str, override: str | None = None) -> i18n.Lang:
    """The language of the wizard: the flag, then config.yaml, then the default.

    Reading the config may fail in every way a fresh install can — no file yet, a file
    somebody is still editing — and none of those is a reason to say nothing at all.
    """
    if override:
        return i18n.normalize_lang(override)
    try:
        from .config import load_config

        return i18n.normalize_lang(getattr(load_config(config_path), "language", None))
    except Exception:  # noqa: BLE001 — an unreadable config still gets a wizard
        return i18n.normalize_lang(None)


def main(argv: Sequence[str] | None = None) -> int:
    """The `sorta-setup` entry point — what the installer runs when it has finished.

    The `finally` is the whole of the second defect F223 fixes: an error has to be read
    exactly as much as a summary, and until this the two disappeared at the same speed —
    with the window.
    """
    args = build_parser().parse_args(argv)
    lang = language(args.config, args.lang)
    try:
        if args.restore_cpu:
            return restore_cpu(lang, load_manifest(args.manifest))
        try:
            chosen = selected_tiers(args.tiers)
        except ValueError as exc:
            say_console(str(exc))
            return 2
        # F230: the card is probed HERE, once, and handed to the wizard. Not inside
        # `run_setup`, so that the one call to `nvidia-smi` belongs to the entry point and
        # a caller which knows the hardware (or has no business asking) can say so.
        return run_setup(lang, manifest=load_manifest(args.manifest),
                         config_path=args.config, chosen=chosen, card=accelerator())
    finally:
        hold_console(lang)


if __name__ == "__main__":  # pragma: no cover — the console-script wrapper calls main()
    sys.exit(main())
