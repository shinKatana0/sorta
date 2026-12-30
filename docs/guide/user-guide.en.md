# Sorta — User Guide (English)

> Languages: **English** · [Русский](user-guide.ru.md) · [日本語](user-guide.ja.md)

Sorta helps you find duplicates and organize a photo and video library by place, person or event. Work in a local web app or at the command line. A previous collection run covered 380 GB (38,485 files). This is an example, not a capacity limit.

- Indexing works on CPU. Windows setup and optional models can download packages or weights. Photo analysis runs locally by default.
- **Sorting preserves file contents.** Sorting *moves* or *copies* files; EXIF is
  never rewritten. With `--copy` the originals stay exactly where they are.
- **Two ways to use it:** a guided **web UI** (`sorta ui`) or the **CLI**. They wrap
  the same engine — pick whichever you prefer.

---

## 1. Contents

1. [Requirements](#2-requirements)
2. [Installation](#3-installation)
3. [Configuration](#4-configuration)
4. [Core concepts](#5-core-concepts)
5. [Quick start — Web UI (recommended)](#6-quick-start--web-ui-recommended)
6. [Quick start — CLI](#7-quick-start--cli)
7. [The processing pipeline](#8-the-processing-pipeline)
8. [Sorting: cities, people, events](#9-sorting-cities-people-events)
9. [Duplicates](#10-duplicates)
10. [People & face clusters](#11-people--face-clusters)
11. [Events](#12-events)
12. [Albums (collect a slice into a folder)](#13-albums)
13. [Junk, screenshots & documents](#14-junk-screenshots--documents)
14. [Safety, undo & privacy](#15-safety-undo--privacy)
15. [Full command reference](#16-full-command-reference)
16. [Maintenance & diagnostics](#17-maintenance--diagnostics)
17. [Preview cache](#18-preview-cache)
18. [The run log](#19-the-run-log)
19. [Offline models](#20-offline-models)
20. [Configuration reference](#21-configuration-reference)
21. [The Review workspace](#22-the-review-workspace)
22. [Search by words](#23-search-by-words)
23. [Animals and frame quality](#24-animals-and-frame-quality)
24. [Troubleshooting](#25-troubleshooting)

---

## 2. Requirements

Sorta reads HEIC and HEIF photos and generates JPEG previews. It does not re-encode your originals as HEIC.

Face recognition is optional. If you select it during setup or run it for the first time, InsightFace may download the buffalo_l models (about 400 MB). The provider permits these weights for non-commercial research only. Without the models, you can still index photos, find duplicates and browse existing previews.

| Component | Requirement |
|---|---|
| OS | Windows or Linux (see the note on macOS below) |
| Python | 3.11 – 3.14 (`requires-python >=3.11,<3.15`) |
| Package/env manager | [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip` |
| `exiftool` | **Required** for HEIC/RAW/video metadata (dates, GPS, orientation) — essentially any modern phone photo. Without it Sorta falls back to Pillow, which only reads JPEG/PNG/TIFF/WEBP and no video. |
| Disk space | Enough for the new structure. `--copy` duplicates data (×N). `sorta album` (hardlinks) uses almost no extra space (same volume, NTFS/ext4/APFS). Plus the SQLite index and (optionally) thumbnails, both small relative to the photo collection. |

Sorta's ML backend (faces, CLIP/OCR for junk classification) is installed via one of
two **mutually exclusive install profiles** — pick the one matching your hardware:

| | CPU profile (the `cpu` extra) | GPU profile (the `gpu` extra) |
|---|---|---|
| Hardware | Any x86‑64 machine, no GPU needed | NVIDIA GPU + driver supporting **CUDA 13** (verified on Blackwell/RTX 5090) |
| Backend | `onnxruntime` (CPU) + CPU‑build torch/torchvision | `onnxruntime-gpu` + CUDA 13/cuDNN 9 runtime (pip wheels) + CUDA‑build torch/torchvision |
| Base tier speed | **Measured 2026‑08‑22** on 40 295 files (26 447 canonical), 24 logical cores, cold preview cache: index 5 min 40 s · geo 3 s · phash 19 min 07 s · dupes 1 s — **24 min 51 s** for everything that gets a collection sorted by city. Nineteen of those minutes are the first decode of 24 504 frames into the preview cache; the GPU profile spends **19 min 02 s** on the same work, so that part is not a CPU penalty at all. Errors: 0 | The same stages inside the 2026‑08‑05 run (§8), where `phash` costs 45 s because it runs fifth and the cache is already full |
| Faces / CLIP speed | Works, correctly, just **slow** — expect hours of `faces`/`junk`/`landmarks` on a large collection. Fine for city‑sorting + duplicates (faces/events are opt‑in anyway, see §8), usable for smaller collections with faces/events on. | Fast. Measured on 2026‑07‑28 on a 24,196‑photo collection, faces+events+junk enabled: **≈ 40 min** for a full run without the deep tier. The optional deep VLM tier (`vlm.enabled` + the `vlm` extra) adds **+122 min**, but only once — per‑stage breakdown in §8. |
| RAM | **4 GB is not enough** — a run with the classification tier died there (Linux VM, 2026-08-09); **6 GB was enough** on the same profile (Windows VM), 8 GB+ is comfortable. Indexing/hashing is the RAM‑heavy part, independent of profile | Same, plus whatever the GPU driver reserves |
| VRAM | n/a | **~3 GB** for base + faces (measured on RTX 5090: CLIP ViT‑L ≈2.0 GB + buffalo_l ≈0.6 GB) — a **≥4 GB** GPU is comfortable. The optional deep VLM tier (Qwen2.5‑VL‑3B) adds ≈7 GB (estimated from the 3B fp16 model, not measured) → **≥8 GB** total |


**A run says so before it starts.** Below the threshold, `sorta run` and the run screen
print one line — what is free, what is needed, and what can be switched off (Deep analysis
and the frame classification) — and then let you start anyway: memory moves, and somebody
else's browser may give a gigabyte back a minute later. Above the threshold, and on a
platform the reading cannot be taken from without a new dependency (macOS), there is silence.

The timings and VRAM figures are observations from our hardware, not a guarantee —
your mileage will vary with collection composition (video previews, RAW files, and
faces per photo are the main cost drivers).

**macOS is not promised.** There is no Mac here to check on, so nothing about it has been
verified: the accelerator module carries the Metal/CoreML rungs, and the `macos-latest`
job in CI is marked **advisory** for exactly that reason — it reports, and its answer
decides nothing. Read that as *untested*, not as *supported*; the paths, commands and
numbers in this guide are Windows and Linux.

---

## 3. Installation

### 3.1 Before you install

```bash
git clone https://github.com/shinKatana0/sorta.git
cd sorta

# Install exiftool — REQUIRED for HEIC/RAW/video metadata:
#   Windows: winget install OliverBetz.ExifTool
#   Debian/Ubuntu: sudo apt install libimage-exiftool-perl
# (the Windows installer, §3.7, carries its own copy — this step is for a checkout)

# Create your config from the template
cp config.example.yaml config.yaml
```

Without `exiftool` Sorta falls back to Pillow, which reads JPEG/PNG/TIFF/WEBP only:
no video at all, and no dates, GPS or orientation from HEIC/RAW. On a phone
collection that is most of the metadata Sorta sorts by, so treat it as required, not
optional.

**There are exactly three shapes of an install, and a command that works on one may not
exist on another.** Every piece of advice below — and every hint the program itself
prints — names the form it belongs to, so check which one you are on before copying a
line out of here:

| form | what it is | how tiers and profiles are changed |
|---|---|---|
| a checkout | the sources plus a project venv (§3.4) | `uv sync --extra gpu --extra dev` |
| `uv tool install` | a wheel on your PATH, no project directory (§3.3) | `uv tool install --force "…[gpu]"` |
| an installed copy | what `sorta-<version>-setup.exe` leaves behind (§3.7) | `sorta-setup --tiers gpu` |

`sorta doctor` names which of the three it is running from — the `install:` half of its
`install profile:` line (§3.5) — and every repair command it suggests is chosen by that
answer. An installed copy has no project directory and no `dev` extra, so `uv sync` is
not a thing it can be told to run.

### 3.2 Pick a hardware profile

Sorta's ML backend (faces, CLIP/OCR) needs exactly one hardware profile. `cpu` and
`gpu` are **mutually exclusive** extras (`tool.uv.conflicts` in `pyproject.toml`) —
install one, never both. What each combination actually resolves to (from `uv.lock` for 0.7.1):

| Extra | What gets installed |
|---|---|
| `cpu` | `torch==2.13.0+cpu`, `onnxruntime` |
| `gpu` | `torch==2.13.0+cu130`, `onnxruntime-gpu` |
| `gpu,vlm` | the `gpu` set + `transformers==5.27.1` |
| `cpu,vlm` | the `cpu` set + `transformers==5.27.1` |

`vlm` is the optional deep VLM classification tier (`vlm.enabled` / `--deep`,
see §8); without it that tier silently falls back to the fast CLIP tier. `dev` adds
the quality-gate tools (ruff, mypy, pytest) — needed only to run `scripts/check.py`
or the test suite.

### 3.3 Install the `sorta` command (`uv tool install`)

> **`uv tool install` has no `--extra` flag.** The extra goes *inside the package
> specification*, in the same quoted argument as the path:
> `uv tool install "C:\path\to\sorta[gpu]"`. This is exactly where a real install
> went wrong: the command was run without the extra, so it resolved the plain
> package, quietly built the **CPU** profile, and torch arrived as `+cpu` on a
> machine with a perfectly good GPU.

```bash
# CPU only
uv tool install "C:\path\to\sorta[cpu]"

# GPU (NVIDIA / CUDA 13)
uv tool install "C:\path\to\sorta[gpu]"

# GPU + the deep VLM tier
uv tool install "C:\path\to\sorta[gpu,vlm]"

# CPU + the deep VLM tier
uv tool install "C:\path\to\sorta[cpu,vlm]"

# …any of them editable, for local code changes
uv tool install -e "C:\path\to\sorta[gpu]"
```

`C:\path\to\sorta` is your checkout; `.` works when you are already inside it
(`uv tool install ".[gpu]"`). Always quote the whole argument — unquoted `[...]` is
glob syntax in most shells.

- **Use `-e` if you are going to edit the code.** A non‑editable install is a
  snapshot: you change a file, run `sorta` again, and it keeps behaving like the old
  copy, with nothing on screen to explain why. With `-e` your edits are live and no
  reinstall step exists to forget.
- **Switching profile, or updating a non‑editable install after `git pull`** —
  reinstall with `--force` and the extra you want:
  `uv tool install --force "C:\path\to\sorta[gpu]"`.
- Once Sorta is published to PyPI, the same shape becomes
  `uv tool install "sorta[gpu]"` — no local checkout needed.

This resolves `pyproject.toml`'s profile/index setup (the `pytorch-cu130` /
`pytorch-cpu` indexes) exactly like `uv sync` does, and puts a `sorta` command on
your PATH: from here on run `sorta ui`, `sorta index …` and the rest from any
terminal, in any directory — no `uv run`, no activated virtualenv.

### 3.4 A development environment (`uv sync`)

```bash
uv sync --extra gpu --extra dev      # NVIDIA GPU + CUDA 13 driver
# or
uv sync --extra cpu --extra dev      # no NVIDIA GPU

# Activate it once per shell session:
.\.venv\Scripts\Activate.ps1         # Windows PowerShell
source .venv/bin/activate            # Linux/bash
```

`uv sync` is the one that takes `--extra` as a flag, and it needs the profile spelled
out just as much: pass `--extra cpu` or `--extra gpu` explicitly, because neither is
chosen for you. GPU wheels pull the CUDA 13 runtime as ordinary pip packages — no
system CUDA Toolkit required. With the venv active, `sorta …` runs straight out of
your checkout and code edits are visible immediately.

> **Don't run `uv run sorta …` as your everyday command.** `uv run <cmd>`
> re‑syncs the environment against `pyproject.toml`'s base dependency set before
> every invocation — unless you repeat `--extra <profile>` on that exact command
> every single time, the resync silently drops your GPU packages (torch falls
> back to a CPU build) each time you run it. A tool install (§3.3) and an activated
> venv both sidestep this entirely, which is the whole point of installing once
> instead of invoking through `uv run`.

### 3.5 Right after installing: `sorta doctor`

`sorta doctor` is the one command to run before anything else. It touches no
database and downloads nothing — it just reports what the install actually became:

```
$ sorta doctor
Interpreter: /home/you/.local/share/uv/tools/sorta/bin/python
Environment manager uv: /home/you/.local/bin/uv
Command sorta: /home/you/.local/bin/sorta
Metadata reader exiftool: /usr/bin/exiftool
Installed tiers:
  Base tier: in place
  Faces: packages in place, the models (buffalo_l, 400 MB) download on the first run of the stage
  Recognising what is in a frame: packages in place, the models (ViT-L-14, 1.6 GB) download on the first run of the stage
  Search by words: packages in place, the models (XLM-RoBERTa, 1.4 GB) download on the first run of the stage
  NVIDIA acceleration (CUDA 13): in place
  Deep tier (VLM): not installed (missing: transformers, accelerate, qwen-vl-utils)
  To add a tier: run sorta-setup.
torch: 2.13.0+cu130 (CUDA available: yes, device: NVIDIA GeForce RTX 5090 Laptop GPU)
onnxruntime providers: TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider (CUDA: yes)
NVIDIA GPU in the machine (nvidia-smi): yes
install profile: gpu (install: tool)
mismatch: no
geo data: /home/you/.local/share/uv/tools/sorta/lib/python3.13/site-packages/sorta/data/geo/places.tsv (9.2 MB)
Run log: /home/you/.cache/sorta/logs/sorta.log
Preview cache: /home/you/.cache/sorta/previews
```

How to read it, line by line:

- **`Interpreter:` / `Environment manager uv:`** — which python and which `uv` this run
  is using. An installed copy ships its own; a shadowed PATH would otherwise turn every
  line below into a statement about a different installation.
- **`Command sorta:`** — where the command you just ran lives. `not on PATH` means
  `uv tool install` put it somewhere your shell does not look, which is the first thing
  that happens on a clean Linux machine — see §3.8.
- **`Metadata reader exiftool:`** — `not on PATH` here means HEIC/RAW/video dates, GPS
  and orientation are not read at all. Nothing raises; the photos simply arrive without
  dates, which is why this line exists.
- **`Installed tiers:`** — what the install is made of. Three states, because a tier is
  two halves that fail differently: `in place`, packages present but the model weights
  not downloaded yet, and `not installed (missing: …)` by package name.
- **`torch: … (CUDA available: yes|no)`** — the build you ended up with. On the `gpu`
  profile this must say `+cu130` and `CUDA available: yes`. A `+cpu` build here means
  the extra never made it into the install command (§3.3).
- **`onnxruntime providers: …`** — what face detection can run on. `CUDAExecutionProvider`
  in the list means the GPU is available to it; a list without it means faces run on
  the CPU (§3.6).
- **`install profile: gpu|cpu|mixed|unknown (install: …)`** — which of the two mutually
  exclusive profiles this environment actually ended up on, read off the installed builds
  rather than off what was asked for. This is **the line to read after switching profiles**:
  `onnxruntime` and `onnxruntime-gpu` unpack into the same directory (§3.6), so "the install
  command succeeded" is not the same statement as "the CUDA build is what gets used".
  `mixed` means one stack is on CUDA and the other is not. The `install:` half says which
  kind of install this is — `checkout`, `installed` (the Windows installer's copy) or
  `tool` (`uv tool install`) — and it is what decides which repair command the `PROBLEM:`
  lines below name: a checkout is told `uv sync --extra gpu --extra dev`, an installed copy
  is told `sorta-setup --tiers gpu`, and neither is ever shown the other's command.
- **`mismatch: yes`** — torch is a CPU‑only build while onnxruntime does have CUDA.
  Faces would still use the GPU while CLIP and OCR quietly run on the CPU, which is
  the slow, silent failure this line exists to catch.
- **`geo data: …places.tsv (N MB)`** — the bundled GeoNames database, the thing city
  sorting resolves coordinates against. It must exist and be non‑empty; if the line is
  prefixed with `⚠` and says FILE NOT FOUND / FILE IS EMPTY, every coordinate resolves
  to an empty place and the fix is a reinstall (or `python scripts/build_geodata.py`
  in a checkout).
- **`Run log:`** — where the run log is written (§19).
- **`Preview cache:`** — where decoded previews are cached (§18); a
  ` (DISABLED)` suffix means the cache is switched off. On Linux a `⚠` line follows it
  when the directory is readable by other local accounts, with the `chmod 700` that
  closes it (§3.8).

The capture above is a Linux install with `language: en`; the labels follow `language`,
except the two health summaries (`torch`/`onnxruntime` and `geo data`), which come from
the diagnostics module and stay English in every language. `sorta doctor` reads
`config.yaml` only to learn the output language — it works fine without one, just in the
default language — so the preview path it prints is the default one plus any
`SORTA_PREVIEW_DIR` in the environment.

### 3.6 Known trap: `onnxruntime` overwriting `onnxruntime-gpu`

`insightface` (face detection) depends on the plain `onnxruntime` package, while the
`gpu` extra installs `onnxruntime-gpu`. They are two different distributions that
unpack into the *same* `onnxruntime` directory, so whichever is installed last wins —
and if that is the CPU one, face detection quietly moves to the CPU with no error
anywhere.

The symptom is visible in `sorta doctor`: the providers line has **no**
`CUDAExecutionProvider`, e.g.

```
onnxruntime providers: AzureExecutionProvider, CPUExecutionProvider (CUDA: no)
```

The workaround is to reinstall the GPU package on top, without letting pip resolve
dependencies again:

```bash
python -m pip install --force-reinstall --no-deps onnxruntime-gpu
```

`--no-deps` is not optional here — without it pip re‑resolves `insightface` and drags
the CPU `onnxruntime` right back in. Run it inside the environment Sorta is installed
into (your activated project venv), then re‑run `sorta doctor` and confirm that
`CUDAExecutionProvider` is back in the list.

### 3.7 The Windows installer, and its tiers

Everything above needs `uv` and a terminal. `sorta-<version>-setup.exe` on the releases
page needs neither: it carries the **base tier** whole, installs per user (no
administrator rights), and works with no network afterwards — index, EXIF, geo,
duplicates, sorting by city. `exiftool` is bundled, so HEIC/RAW/video dates and GPS are
read straight away.

> **The Windows installer is unsigned.** Microsoft Defender SmartScreen may warn you or block installation. Compare its SHA-256 with the published checksum before opening it. Keep Windows protections enabled. Before upgrading, close Sorta and back up `%APPDATA%\sorta` and any custom database location. Keep settings and models when uninstalling if you intend to reuse them.

What it puts where:

| what | where |
|---|---|
| the program (interpreter, packages, `uv`, exiftool) | `%LOCALAPPDATA%\Programs\Sorta` |
| your settings | `%APPDATA%\sorta\config.yaml` — a copy of `config.example.yaml`, and **never** overwritten by a reinstall |
| the shortcut | starts `sorta-tray` (§6) — the web app with a tray icon and no console |
| the Start menu | **Sorta**, **Sorta setup** and **Uninstall Sorta** — the way out is an item beside the way in, not an executable in the install directory |
| run log, preview cache | `%LOCALAPPDATA%\sorta\...`, exactly as for any other install |

Right after installing, the wizard (`sorta-setup`) prints what `sorta doctor` found and
offers the heavier tiers one by one, with what each one costs to download:

| tier | download | what it adds | without it |
|---|---|---|---|
| recognising what is in a frame | ~1.6 GB | ViT‑L‑14: photographs told apart from screenshots, documents and product shots — **what the layout runs on**; the same weights serve places by sight and search by words | the classification stage fetches the same 1.6 GB itself, on the first run and in the middle of it |
| faces | ~400 MB | buffalo_l: face detection, clusters, per‑person albums | sorting by people is unavailable; everything else works |
| search by words | ~1.4 GB | XLM‑RoBERTa on top of the tier above: `sorta search`, pinned slices | search says it has no index; the face and class slices, the verdicts and the city layout are untouched |
| NVIDIA (CUDA 13) | ~2.5 GB | the `gpu` profile — the CUDA builds of torch/onnxruntime | the model stages stay on the CPU: they work, but slowly |
| deep tier (VLM) | ~7 GB | the `vlm` extra + Qwen2.5‑VL‑3B: the `product` class, on‑screen rescue | the `product` class never appears; the fast tier answers the rest |

**Saying no to all of them is a normal answer** — what you have then is a working product,
not a trimmed one. Any tier can be added later: run **Sorta setup** from the Start menu
(or `sorta-setup`) again. The weights are not inside the installer, which is why the tiers
are priced in this table rather than in its size.

**Every tier you say yes to is downloaded there and then** — all of them, not just the
first — where somebody is at the screen and a refusal can be explained on the spot,
instead of arriving in the middle of a run that looks, from outside, exactly like a hang.
Each download reports itself on **one line, redrawn in place** ("X of Y so far", at least
every 5 seconds), counted off the bytes on disk across all three caches Sorta's models can
land in; the libraries' own progress bars are silenced for the duration, so what you watch
is one counter and not three. Anywhere the output is collected rather than displayed — the
run log, another screen — the same line simply arrives as separate lines. The 7 GB
one says before it starts that it will take tens of minutes. Answering no is still allowed
and costs only the timing: the stage fetches the same file on its first run, and the run
screen says so before it starts and shows how much of it has arrived (§6). If the download
fails — no network, a certificate — the install stays exactly as it was and the program
works.

**The acceleration row is asked knowing what card is in the machine** (F230). The wizard
runs `nvidia-smi` once before it asks, and the question follows the answer:

- **a card whose driver is new enough** (CUDA 13 needs an r580 driver or newer) — the card
  and the driver version are named, the answer defaults to **yes**, and what a refusal costs
  is stated in **hours** rather than in megabytes: without this row the model stages run on
  the processor;
- **a driver that is too old** — that is said, with the version found and the version needed,
  and the row is **not offered**: those 2.5 GB of CUDA wheels would not import at all. Update
  the NVIDIA driver and run the setup again;
- **no NVIDIA card** — said out loud, and the row is not offered either. Everything is
  computed on the processor, which is a working setup and not a broken one.

**There is a way back.** This is the one row installed with `--reinstall`: it *replaces* the
working CPU profile instead of adding to it. `sorta-setup --restore-cpu` puts that profile
back, and the wizard prints that command the moment it changes the profile. Afterwards read
the **`install profile:`** line of `sorta doctor` (§3.5) — `onnxruntime` and `onnxruntime-gpu`
unpack into the same directory (§3.6), so that line is the only thing that can say which
profile actually won. In a checkout the same two moves are `uv sync --extra gpu --extra dev`
and `uv sync --extra cpu --extra dev`, and every hint the program prints names the form that
works on the install reading it.

**Search by words needs the first row**, and the wizard says so instead of quietly adding
it: a query is matched by encoding the pictures with ViT‑L‑14 and the words with
XLM‑RoBERTa, so half of it lives in the tier above. Choosing search by words brings that
tier along; a machine that already has it downloads nothing twice.

### 3.8 Linux, from a clean machine

**On Linux `uv tool install` is the install**, and there is no second path: no AppImage,
no deb/rpm, no snap or flatpak, now or later. That is a decision, not a gap — a package
nobody maintains turns into an outdated version under the author's name within six
months, which is worse than not shipping one. Windows gets an installer because there a
terminal genuinely is the obstacle; here it is one line, and updates are one line too.

The whole path, on a machine that has nothing on it yet:

```bash
# 1. exiftool — required for HEIC/RAW/video dates, GPS and orientation
sudo apt install libimage-exiftool-perl
# Fedora: sudo dnf install perl-Image-ExifTool · Arch: sudo pacman -S perl-image-exiftool

# 2. uv itself
curl -LsSf https://astral.sh/uv/install.sh | sh

# 3. Sorta, with the extra that matches your hardware ([cpu] without an NVIDIA card,
#    add `tray` for the icon: "./sorta[gpu,tray]")
git clone https://github.com/shinKatana0/sorta.git
uv tool install "./sorta[gpu]"

# 4. ...and it says out loud what it became
sorta doctor
```

Updating later: `git pull` in the checkout, then
`uv tool install --force "./sorta[gpu]"` — the same line with `--force`.

What actually breaks, in the order you meet it. **Every one of these is answered by
`sorta doctor` in words** (§3.5); the guide repeats them so you can read them before they
happen, not instead:

- **`sorta: command not found` right after a successful install.** `uv` puts its commands
  in `~/.local/bin`, and the shell you installed from does not have that directory on
  `PATH`: Ubuntu's default `~/.profile` adds it only if it already existed when the shell
  started, and other distributions do not add it at all. uv's warning about this scrolls
  past inside the resolver output. Fix: `uv tool update-shell`, then a new terminal. Until then the command still works by
  its full path (`~/.local/bin/sorta doctor`), and `doctor` prints the directory it is in.
- **Photos with no dates and no places.** `exiftool` is not a python package — no install
  command brings it, and without it Sorta falls back to Pillow, which reads no HEIC, no
  RAW and no video. `doctor` says `Metadata reader exiftool: not on PATH` and prints the
  install command for your distribution.
- **A CPU torch on a machine with a card.** `uv tool install` has no `--extra` flag; with
  the extra outside the quoted spec you get the CPU profile and no error (§3.3).
  `doctor`'s `torch:` line is where that shows up, and §3.6 is the related
  `onnxruntime`/`onnxruntime-gpu` trap.
- **A preview cache your housemates can read.** The cache holds decoded copies of the
  whole collection, one of which may be a passport. Sorta creates it `0700`, and it does
  not change the permissions of a directory that already existed — repairing somebody
  else's directory is not an indexer's business. `doctor` warns when the mode is not
  private and prints the `chmod 700` that closes it.
- **No tray icon, and that is normal.** GNOME dropped the notification area in 3.26, so
  on many desktops there is nowhere for an icon to go. `sorta-tray` notices, says why,
  and keeps serving with the address on the console — the same behaviour as `sorta ui`.
  It is never an error and never a reason for the program not to start.

---

## 4. Configuration

Sorta reads `config.yaml` (copy it from `config.example.yaml`). The two settings you
must review:

```yaml
sources:
  - "D:/Photos"          # folder(s) with your photos/videos (scanned recursively)
database: "sorta.db"     # where the SQLite index is stored
language: ru             # UI/folder language: ru | en | ja  (default en)
```

- **`sources`** — one or more root folders to scan. You can also pass the folder on
  the command line (`sorta index /path/to/photos`), which overrides this.
- **`language`** — controls the language of generated **folder names** (e.g.
  `Россия/…` vs `Russia/…`), the **web UI** chrome and the **CLI's console
  messages**. Supported: `ru`, `en`, `ja`. With the key absent, the language is `en`.

> **Note:** the one exception is the `--help` texts. They live in typer decorators and
> are evaluated at import time, before any config is read, so `sorta --help` and
> `sorta sort --help` stay English whatever `language` says. Everything else — folder
> names, the web UI, progress lines and command summaries — is localized. See the
> worked examples in §7 and §9 for what real CLI output looks like, and §25 if it
> renders as `????` in your terminal.

See the [Configuration reference](#21-configuration-reference) for every option.

---

## 5. Core concepts

**Index is separate from sorting.** First a pipeline fills a SQLite **index**
(metadata, geolocation, face embeddings, clusters, events, junk classification).
Sorting is just *applying a view* of that index to the filesystem. Switching sort
modes (city ↔ person ↔ event) does **not** require re‑scanning.

**Dry‑run by default.** `sort` and `album` print a plan and write nothing until you
add `--apply`. Always review the plan first.

**Journal & undo.** Every move/copy/link is written to a journal *before* the
filesystem operation; `sorta undo` reverses the last batch. Hashes (blake3) are
verified before moving; name conflicts get a `_1`, `_2` suffix — an existing file is
never overwritten.

**Three transfer modes.**
- **move** (default for `sort`) — relocates the file. One structure on disk.
- **copy** — duplicates the file; originals untouched. Multiple structures possible,
  at ×N disk cost.
- **link** (hardlink, default for `album`) — a second name for the same bytes; near
  zero extra space; falls back to copy across volumes/filesystems.

**Canonical structure + albums.** The recommended model: a single **canonical**
structure by city, plus on‑demand **albums** (a specific person / event) collected
into separate named folders via hardlinks.

---

## 6. Quick start — Web UI (recommended)

The web UI is the easiest path and needs no terminal knowledge beyond starting it.

```bash
sorta ui                       # opens a local server on http://127.0.0.1:8756
```

**What a launch does, in the order it does it** (F227). From the installer's shortcut
there is no console to read and the first launch is the slow one — 5.65 s to a bound port
on a fast machine with the payload interpreter, and tens of seconds on a virtual machine
with a cold disk. So:

- a small **"Sorta is starting"** window goes up *before* the program itself is imported.
  It lives in a process of its own and closes as soon as the tab has been asked for;
- **the port is the first question asked**, before the config, the index or anything
  heavy. A **second click on the shortcut therefore costs a TCP connect** and opens a tab
  of the copy that is already running — it does not start a second one, and it does not
  meet a busy-port error;
- **the program is handed over as soon as the server can answer.** The environment
  header, the graphics-card check and the geo-data check are diagnostics, not service —
  3.9 s of the 5.65, and the torch import inside them costs 13.96 s on its own — so they
  now run on a thread of a program that is already serving, writing the same lines into
  the same run log (§19). `sorta ui` does the same: the address is printed and the page
  answers while the card is being probed. `sorta doctor` still probes for real, on
  request;
- while the launch is still finishing, the page names the step it is on in words, in all
  three languages, and **shows the program by itself** when the last one is done —
  nothing to reload. There is deliberately **no percentage**: the steps differ in length
  by two orders of magnitude. Each step also writes `startup step=<name> elapsed=<sec>`
  into the run log, so "why was it slow" is answered out of a file.

Then in the browser there are five tabs: **Overview · Review · Layout · Slices ·
Moves**. They are named after **what you do to the collection**, not after the pipeline
stages, because there are exactly three things you can do to it and they differ in what
happens to the files:

- **the canon** — one city layout; the files physically move, and there is only one
  such structure;
- **slices** — people, events, animals, products, screenshots, a query in words: as
  many as you like, gathered as hardlinks, so making and dropping one is free;
- **the junk** — a subtraction: the frames that have to be looked at by eye and partly
  thrown away.

1. **Overview** tab → the state of the collection on one screen: how many files are
   indexed, photos and videos, duplicates, read errors, events; where the place came
   from (exact GPS, set by hand, inherited from the session/trip/folder name,
   recognised from the frame) and how many frames have no place at all; what the
   classifier decided (personal photos, products, documents, screenshots, memes — by
   which signal and which tier); whether a layout has run, where to, in which mode and
   how many files made it. The numbers are **clickable**: a click takes you to the tab
   where you can act on that group. **Starting a run lives here too**: the path to the
   photo folder, the stage checkboxes and the **Process** button — the state of the
   collection and the run that changes it are one question asked at two moments in
   time. Enter the path, tick **"Detect faces"** and **"Detect events"** if you want
   them (both **unchecked by default** — the pipeline's slowest stages, opt‑in on
   purpose, see §8) and click **Process**: it runs in the background with per‑stage
   progress (index → geo → landmarks → classify → [faces] → [events] → junk →
   near‑duplicates).
   You can close the tab; processing continues.
2. **Review** tab → one workspace for everything that has to be looked at by eye and
   partly deleted: **Duplicates**, **Blurred**, **Closed eyes**, **Low resolution** —
   four slices of a single tab, described in §22.
3. **Layout** tab → the canon. Two questions are in the open: **where to lay it out**
   and **by what** — by city (`Country/City/Year/District`), by person or by event.
   The rest — move or copy, the manual corrections to the plan, the place for a group
   of frames, expanding the tree — sits behind the **Layout settings** gear next to
   the button that starts it. Always visible.
4. **Slices** tab → everything built **on top of** the canon: **With people**, **Group
   photos**, **Portraits**, **People** (the named face clusters), **Events**,
   **Animals** and the classifier's buckets — **Products**, **Documents**,
   **Screenshots**, **Memes**. At the top of it sits the **search line** (§23). Any
   slice is gathered into its own folder with **Collect into folder**, hardlinks by
   default, so it can be gathered and dropped as often as you like. In the classifier's
   buckets, tick the frames that landed there by mistake and press **Return to
   photos** — they go back into the city layout; the model's verdict is not rewritten,
   and the return itself is reversible with **Undo the return**.
   **Documents are shown without thumbnails** — file name and date only. That is a
   rule, not an unfinished corner: this bucket holds passports, certificates and
   medical forms, and Sorta neither opens nor renders them even locally; the name and
   the date are enough to decide.
   **The first three slices are different in kind from the rest** and their caption says
   so. **With people** / **Group photos** / **Portraits** are read straight off the face
   detection: a frame is there because a box was found on it, not because a score cleared
   a line, so there is no confidence on the cards and nothing to tune. Their only two
   numbers are geometric — `features.group_photo_faces` (3 faces or more make a group
   photograph) and `features.portrait_face_share` (one face covering ≥ 8% of the frame
   area makes a portrait), both in §21. Until the faces stage has run they say **so** —
   "the faces stage has not run" — instead of showing a zero, because nothing was
   measured and "you have no photographs with people in them" would be a claim about
   your archive. From the terminal these are `sorta album people|group|portrait` (§13).
5. **Moves** tab → after you apply a layout/album, see exactly what went where. This is
   also where a layout is **rolled back** (§15). Always visible.

**Where the familiar tabs went.** Nothing was removed, the grouping changed: Process
moved inside Overview, Cities is now called Layout, Duplicates became the first slice of
Review, and People, Events and the classifier's buckets (now **Utility frames**, §14)
became panels of Slices. Inside
Slices, People and Events appear only once face clusters or events exist — that is,
after a run with faces/events enabled (or after `sorta faces`/`sorta events`).

**Why Review comes before Layout.** Frames marked for deletion leave for the `_delete`
folder during `sort --apply` — the same moment the canon is built — and the albums of a
slice are hardlinks *out of the canon*. Gather the albums before you have been through
the junk and you get links to what you threw away. It is not forbidden: the Layout tab
shows a warning while the Review still holds undecided frames, and nothing more. The
collection is alive, "gather" happens again and again, and a locked tab would cost more
than the mistake it guards against.

**There is no "Re-run selected" button any more.** The stages skip what is already done
by themselves — a repeat run touches only new and changed files — so starting a run is
one **Process** button rather than a choice of stages. The button went, not the route:
the HTTP endpoint `POST /api/process/rerun-optional` is still there for external callers.

The run block on the **Overview** tab has two more checkboxes beyond faces/events, both
reflecting `config.yaml` and acting as a full override for this run only (checked =
force on, unchecked = force off) — the UI equivalent of the CLI's `--deep`/`--no-deep`
and `--geo online`/`--geo offline` (§8):

- **"Deep analysis (VLM)"** — **permission to load the model, and nothing else**. The
  checkbox computes nothing by itself and costs nothing: the time is on the lines below
  it, and each of them states its own. Anything at all only takes effect if the model is
  *both* permitted (this checkbox, `--deep`, or `vlm.enabled: true` in config) *and*
  installed (the `vlm` extra — `sorta-setup --tiers deep` on an installed copy,
  `uv tool install ".[gpu,vlm]"` or `uv sync --extra gpu --extra vlm --extra dev`
  on the other two forms, §3.1) — without that extra the run silently
  falls back to the fast CLIP tier, and the UI hint under the checkbox says so.
- **"Product recognition"** — `vlm.products` (§21), the line under the master switch.
  This is the deep classification tier, named after what it gives you: the `_Products`
  folder of the layout and the slice of the same name come from here, as do the
  corrected `document` verdicts. Without it products are **not few, there are none** —
  the fast tier never produces the `product` class at all. On by default, so a run
  started from an older config does what it always did. The price is a pass over the
  frames the fast tier is unsure about (≈ 95 minutes on the 24,196-photo collection; with
  `features.junk_rescue` on, the candidates are the band above its threshold — 955
  frames, ≈ 12 minutes). The estimate on the run screen shows whichever price applies.
- **"Online geo (more accurate abroad)"** — use online Nominatim reverse‑geocoding
  instead of the bundled offline GeoNames data for this run; sends only GPS
  coordinates, never photos (see §15).

People/Events staying hidden in Slices after a run is expected — it means faces/
events weren't enabled for that run, not that something broke; re‑run with the
checkbox ticked (or `sorta faces`/`sorta events`) and the panel appears.

### The Settings panel

The **Settings** button in the header opens the settings panel. It edits
`config.yaml` for real: the value is written to the file straight away and **there is
no need to restart `sorta ui`** — the next run reads the new one. What lives there:

- **Deep analysis (VLM)** — `vlm.enabled` (§21). Unlike the checkbox of the same name
  on the Process tab, which only covers a single run, this toggle writes the value
  into the config for good.
- **Model**, **Preparation threads**, **Frame resolution, px** — `vlm.model`,
  `vlm.workers`, `vlm.max_edge`.
- **Frame quality** — the F113 set, off by default. Grouped by WHAT answers each
  signal, because that is where the whole difference in cost is:
  - **No VLM needed** — computed on a pass that runs anyway: **Look for animals**
    (`features.pets`, threshold `features.pet_threshold`) is answered by **CLIP**, not
    by the model, and works with deep analysis switched off; `features.sharpness_max_edge`
    is the preview size for sharpness, and sharpness itself is the variance of a
    Laplacian — no model at all.
  - **The uncertain band** — the two thresholds that describe the frames the cheap
    signals did NOT settle: the sharpness band (`features.sharpness_band_min` /
    `features.sharpness_band_max`) and `features.subject_score_min`, the CLIP probability
    below which CLIP is saying it does not know what it is looking at. Nothing is asked
    of a model about them any more — the question that was is retired (§24) — and the
    band is what `python scripts/measure_frame_quality.py` reports over.
- **Preview cache ceiling, GB** — `imaging.preview_cache_max_gb` (§18).
- **Folders → folder‑name language** — `language`. The plan below is recomputed
  immediately, with no restart.

Settings do not change mid‑run: while a run is in progress the column says so and asks
you to wait for it to finish.

The server binds to `127.0.0.1` only (not reachable from the network). Stop it with
**Quit** in the top-right corner of the page, or with `Ctrl+C` in the terminal it was
started from — both close it the same way. If a run, a layout or a rollback is in
progress, **Quit** does not close anything: it says what is going on and asks whether to
interrupt it, and only your answer closes the program.

---

## 7. Quick start — CLI

These examples assume `sorta` is already on your PATH — via `uv tool install` or
an activated venv (§3). Don't prefix them with `uv run`; see the warning in §3 for
why.

```bash
# 1) Index a folder (metadata, hashes, exact duplicates)
sorta index /path/to/photos

# 2) Run the base pipeline (geo, landmarks, junk) + near-dup hashes — no faces/events
sorta run
sorta phash

# 2b) ...or opt into faces/events too (the slow stages, see §8):
sorta run --faces --events

# 3) Preview the city sort (dry-run — writes a CSV + HTML plan, moves nothing)
sorta sort --by city --dest /path/to/sorted

# 4) Apply it (copy is non-destructive; drop --copy to MOVE)
sorta sort --by city --dest /path/to/sorted --copy --apply

# Undo the last batch if needed
sorta undo
```

### Worked example, start to finish

Everything below is **real command output**, captured against a small synthetic test
collection (13 generated JPEGs with embedded EXIF/GPS: a 2‑day "Paris" trip, a
"Tokyo" day that's too small to become an event, an exact duplicate, a near‑duplicate,
a screenshot, and two placeholder "face" images used only to exercise the pipeline —
not real photographs of anyone). It's here so you know exactly what to expect; the
full walkthrough of every mode continues in §9–§13. The output below is what the
default `language: en` prints; set `language: ru` or `ja` and the same commands say the
same thing in that language (§4).

```
$ sorta index -c config.yaml
Done: +13 new, ~0 updated, 0 skipped, 0 errors, 1 duplicates marked

$ sorta geo -c config.yaml
Done: 12 files — exact_gps 10, session_inferred 1, trip_inferred 0, path_inferred 0, unknown 1

$ sorta faces -c config.yaml
Detection: 12 files, 0 faces, 12 without faces, 0 errors
Clusters: 0 (faces in clusters: 0, noise: 0, names kept: 0)

$ sorta events -c config.yaml
Events: 1 automatic (7 files, names kept: 0), 0 manual (0 files)

$ sorta junk -c config.yaml
Classification: 12/12 processed (photo: 11, screenshot: 1)

$ sorta phash -c config.yaml
pHash computed for 13 photos. Report: sorta dupes --near

$ sorta stats -c config.yaml
Files in the index: 13 (+0 with errors)
  with GPS:           11 (84%)
  date from exif     : 13 (100%)
  date from filename : 0 (0%)
  date from mtime    : 0 (0%)
  duplicates:         1
Geo (places): 12
  exact_gps       : 10 (83%)
  unknown         : 1 (8%)
  session_inferred: 1 (8%)
```

A few things worth noticing here (real, not edited for effect):
- `index` found **13** files but `stats` later also says 13 — the exact‑duplicate
  file *is* indexed (with `dup_of` set), it just doesn't get its own place/event/junk
  row, which is why `geo`/`junk` report **12**.
- `faces` genuinely found **0 faces** in the two placeholder images — a real
  photographic‑face detector doesn't fire on flat vector art, which is exactly why we
  didn't fabricate a "found 2 faces, named Alice" example here. See §11 for how the
  person workflow looks once you point it at real photos.
- `events` built **1** event from **7** files (the Paris trip); the 4 Tokyo files
  stayed below `events.min_event_size` (5) and fall back to a `no_event` bucket in
  event‑mode sorting (§9) — a real, useful demonstration of that threshold, not a bug.
- `landmarks` isn't shown above because on this data it found nothing to do (no
  GPS‑less file sits near enough to a real landmark in the bundled catalogue) — see
  §9 for how it fits in when it does.

---

## 8. The processing pipeline

`sorta run` (or the UI **Process** button) executes these stages in order. Each is
also a standalone command and is **incremental** (re‑running only processes
new/changed files):

| Stage | Command | Runs by default? | What it does |
|---|---|---|---|
| Index | `sorta index [dir]` | always | Scan files, read EXIF/dates, compute blake3 hashes, mark exact duplicates. |
| Geo | `sorta geo` | always | Resolve each file's place from GPS; infer place for GPS‑less files from time‑adjacent neighbours, then from the whole trip when its GPS frames agree on the city and surround the file in time (offline GeoNames, or online Nominatim if enabled). |
| Landmarks | `sorta landmarks` | **opt‑in** (`--landmarks`, or `features.landmarks`) | Visual place guess for GPS‑less scenes, conservative threshold — fills in city for e.g. an indoor landmark photo with no GPS. Off by default since F222: 143 places out of 26,137 frames (0.55%) for 1.6 GB of weights and ~4.3 min a run, see §24. |
| Classify | `sorta classify` | always | Decide what each photo IS: `photo` / `screenshot` / `meme` / `document` / `product` (heuristics + CLIP + text‑density). The `product` class (an item photographed for sale) comes from the deep VLM tier only — the fast tier never produces it, see §14. Runs **before** faces so that the faces stage does not look for people in screenshots and receipts; a photo with no verdict yet is detected as usual. |
| Faces | `sorta faces` | **opt‑in** (`--faces`) | Detect faces (insightface), compute embeddings, cluster people (HDBSCAN). The slowest stage; skipped unless you ask for it. |
| Events | `sorta events` | **opt‑in** (`--events`) | Group photos into events by time gaps + city; name them by date + city. Independent of faces — enable either, both, or neither. |
| Junk | `sorta junk` | always | Everything the verdicts leave: frame quality (sharpness, and the sharpness inside each face — which is why this half runs **after** faces), animals, the near‑duplicate keeper, the search index. Run on its own it also does the classification above, so `sorta junk` alone is still the whole stage. |
| Near‑dup hashes | `sorta phash` | always (UI); separate command in the CLI (`sorta run` doesn't call it — run `sorta phash` yourself) | Compute perceptual hashes for near‑duplicate detection. |

**`sorta run` flags** (all optional, all overrides for *this run only* — nothing is
written to `config.yaml`):

```
--faces / --no-faces       Run face detection + clustering this run (default: off)
--events / --no-events     Build events this run (default: off)
--landmarks / --no-landmarks
                           Recognise places by sight this run (CLIP over the
                            landmark list). Default: from config.yaml
                            (features.landmarks — off), so this flag moves it
                            in both directions.
--deep / --no-deep         Use the deep VLM classification tier for junk this run
                            (needs the `vlm` extra — `sorta-setup --tiers deep` on an
                            installed copy, `uv sync --extra vlm` in a checkout;
                            gracefully falls back to the fast CLIP tier without it).
                            Default: from config.yaml (vlm.enabled).
--geo offline|online       Reverse-geocoding provider for this run. `online` is more
                            accurate abroad but sends GPS coordinates (never images)
                            to Nominatim. Default: from config.yaml (geo.provider).
--pets / --no-pets         Look for animals this run (features.pets, §24). CLIP answers
                            it on a pass that runs anyway, so it is cheap.
--by city|person|event     Also print a dry-run sort plan at the end (see §9)
--dest DIR                 Destination for that plan (omit for in-place)
```

`sorta junk` takes the same three quality flags — it is the same stage run on its own.
Like `--deep`/`--geo`, they apply to the current run only and write nothing into
`config.yaml`.

The **base run** (`sorta run`, no flags) is deliberately the fast path: city sorting
and duplicate detection, nothing else. Enable `--faces`/`--events` when you actually
want people/event sorting or albums — running `sorta faces`/`sorta events` on their
own afterwards works exactly the same and is fully incremental either way. Check
coverage anytime with `sorta stats`.

### What it costs

Measured on 2026‑07‑28 on a live collection of **24,196 photos** (RTX 5090, the `gpu`
profile, faces and events enabled):

| Stage | Time |
|---|---|
| `index` | 6.1 min |
| `landmarks` | 2.8 min |
| `faces` | 16.1 min |
| `junk` (fast tier) | 14.1 min |
| `geo`, `events`, `phash` | seconds |
| **Full run without the deep tier** | **≈ 40 min** |
| The deep VLM tier (7,896 candidates out of 24,196) | **+122 min, once** |

"Once" is literal: junk incrementality runs on `media_class.tier`, so a repeated run
only touches new files and frames already labelled by the deep tier are never sent to
the model a second time. The first `--deep` run is an entry price, not a permanent tax
on every processing run.

These are observations from our hardware, not a guarantee: on yours it depends on what
the collection is made of (video, RAW, the number of faces per frame are the main cost
drivers).

---

## 9. Sorting: cities, people, events

```bash
sorta sort --by city   --dest <dir> [--apply] [--copy|--move] [--where …] [--dedupe]
sorta sort --by person --dest <dir> [--apply] …
sorta sort --by event  --dest <dir> [--apply] …
```

- **`--by city`** → `Country/City/Year/District/…` (localized names).
- **`--by person`** → a folder per **named** person (name clusters first — see §11).
- **`--by event`** → `Year/EventName/…`.
- **`--dest`** — target root. If omitted, sorting is **in‑place** (restructures the
  source folder itself — dry‑run, journal and undo still apply).
- **`--copy` / `--move`** — copy (originals kept) or move (default).
- **`--where`** — filter the plan, repeatable: `--where "country=DE" --where "year>=2020"`.
- **`--dedupe`** — route lower‑quality near‑duplicates to a `_Duplicates` folder.
- **`--exclude <path>`** — skip an already‑sorted subfolder.

Files that don't fit a mode land in review folders: `_Unsorted/` (no place / no
date / junk), `_Documents/` and `_Products/` (see §14).

Without `--apply` you get a **dry‑run**: a CSV + a browsable HTML plan in `report_output/` next to
the database, and **nothing is moved**.

### Worked example — `--by city`

Continuing the synthetic collection from §7 (index/geo/junk already ran):

```
$ sorta sort --by city --dest sorted -c config.yaml
sort --by city (dry-run): 12 files -> 4 folders; plan: …\report_output\sort_plan_city_20260721_113247.csv, …\report_output\sort_plan_city_20260721_113247.html
```

The CSV plan (one row per file — `target` is relative to `--dest`) — trimmed to the
columns that matter here:

| path | country | city | target | reason |
|---|---|---|---|---|
| `Screenshots/shot_01.jpg` | | | `_Unsorted/junk/screenshot/shot_01.jpg` | junk |
| `paris_01.jpg` | FR | Paris | `France/Paris/2023/paris_01.jpg` | city |
| `paris_02.jpg` | FR | Paris | `France/Paris/2023/paris_02.jpg` | city |
| `paris_02_edited.jpg` | FR | Paris | `France/Paris/2023/paris_02_edited.jpg` | city |
| `paris_03.jpg` | FR | Paris | `France/Paris/2023/paris_03.jpg` | city |
| `paris_04.jpg` | FR | Paris | `France/Paris/2023/paris_04.jpg` | city |
| `paris_05_nogps.jpg` (no GPS) | FR | Paris | `France/Paris/2023/paris_05_nogps.jpg` | city — place **inherited** from a time‑adjacent Paris photo |
| `tokyo_01.jpg` | JP | Tokyo | `Japan/Tokyo/2023/tokyo_01.jpg` | city |
| `tokyo_02.jpg` | JP | Tokyo | `Japan/Tokyo/2023/tokyo_02.jpg` | city |
| `tokyo_03.jpg` | JP | Katsushika‑ku | `Japan/Katsushika-ku/2023/tokyo_03.jpg` | city — a different GPS point resolved to a different Tokyo ward, which is correct: cities aren't merged just because they're both "Tokyo‑ish" |

Applying it (`--copy` so the originals stay put — drop it to move instead) and the
resulting tree:

```
$ sorta sort --by city --dest sorted_apply --copy --apply -c config.yaml
sort --by city --apply: 12 files -> 4 folders; plan: …
Copied 12, in place 0, errors 0. Undo: sorta undo

$ find sorted_apply -type f
sorted_apply/France/Paris/2023/paris_01.jpg
sorted_apply/France/Paris/2023/paris_02.jpg
sorted_apply/France/Paris/2023/paris_02_edited.jpg
sorted_apply/France/Paris/2023/paris_03.jpg
sorted_apply/France/Paris/2023/paris_04.jpg
sorted_apply/France/Paris/2023/paris_05_nogps.jpg
sorted_apply/France/Paris/2023/person_a_1.jpg
sorted_apply/Japan/Katsushika-ku/2023/tokyo_03.jpg
sorted_apply/Japan/Tokyo/2023/person_a_2.jpg
sorted_apply/Japan/Tokyo/2023/tokyo_01.jpg
sorted_apply/Japan/Tokyo/2023/tokyo_02.jpg
sorted_apply/_Unsorted/junk/screenshot/shot_01.jpg

$ sorta undo -c config.yaml
Undo of batch 2: 12 restored, 0 missing, 0 errors

$ find sorted_apply -type f
(nothing — undo removed every copy)
```

`--dest` folders are localized too — the exact same `sort --by city` on `language: ru`
produces `Франция/Париж/2023/…` and `Япония/Токио/2023/…`; `language: ja` produces
`フランス/パリ/2023/…` and, interestingly, `日本/東京都/2023/桜丘町/…` — a **district**
subfolder (Sakuragaoka‑chō) that doesn't appear for `en`/`ru` on the same file. That's
not a bug: the bundled GeoNames data has Japanese‑localized district names that don't
exist for `en`/`ru`, and `naming.drop_unlocalized_district` (default on) hides a
district segment for a language it can't localize rather than showing a raw
transliterated code.

**Filtering with `--where`:**

```
$ sorta sort --by city --dest sorted_fr --where "country=FR" -c config.yaml
sort --by city (dry-run): 7 files -> 1 folders; plan: …
```

Only the 7 French‑resolved files are planned; everything else is left out of the plan
entirely (not routed to `_Unsorted`).

### Worked example — `--by event`

```
$ sorta sort --by event --dest sorted_event -c config.yaml
sort --by event (dry-run): 12 files -> 3 folders; plan: …
```

| path | event | target |
|---|---|---|
| `paris_01.jpg` … `person_a_1.jpg` (7 files) | `2023-06-10..06-11 Paris` | `2023/2023-06-10..06-11 Paris/<name>.jpg` |
| `tokyo_01.jpg`, `tokyo_02.jpg`, `tokyo_03.jpg`, `person_a_2.jpg` (4 files) | *(none — below `events.min_event_size`)* | `2023/11/<name>.jpg` — the `no_event` fallback, grouped by year/month instead |
| `shot_01.jpg` | | `_Unsorted/junk/screenshot/shot_01.jpg` — junk always wins regardless of mode |

This is the same `min_event_size` threshold from §7/§12 in action: the Tokyo day had
real GPS, real timestamps, a real place — everything except *enough files* to clear
the bar for becoming a named event on its own.

### Worked example — `--by person`

Person‑mode needs **named face clusters** first (§11), which in turn needs `sorta
faces` to actually find faces in real photographs — something our synthetic
placeholder images can't demonstrate honestly (see the note in §7 and the caveat in
§11). Once you've named a couple of clusters on a real collection, the shape of it is:

```bash
sorta sort --by person --dest /path/to/sorted --apply
```

producing `<dest>/<PersonName>/<file>.jpg` for every photo where that person is the
(or the primary, see `sort.multi_person` in §21) named face — everything else that
lacks a named person still needs a place to go, so unnamed‑person photos fall back to
`_Unsorted/`. Junk/screenshot routing and `--where`/`--copy`/`--move`/`--apply` all
work exactly as in the city/event examples above.

---

## 10. Duplicates

- **Exact duplicates** (identical bytes) are detected during `index`; only the
  canonical copy is sorted, the rest stay in place.
- **Near‑duplicates** (visually similar, different size/name) are found via
  perceptual hashing (`sorta phash`, then `sorta dupes --near` or the UI
  **Duplicates** tab).

The UI **Duplicates** tab sorts sameness into **three tiers**, because the cost of a
mistake is not the same in all three:

1. **The same bytes.** Half a real archive. Losing the wrong one of two identical files
   loses nothing, so they are collapsed into a **line with a number** instead of a list
   to work through. Collapsed means off the screen — the files are still on disk.
2. **The same picture in different files** (one pHash, different bytes). The **largest
   file is suggested** (★): resolution and weight are checkable facts, not taste. Tick
   another if you disagree.
3. **Similar frames.** **Nothing is preselected here**, on purpose. Labelled blind over
   111 groups on 2026‑08‑04, no signal we have beats choosing at random (sharpness 27%,
   arithmetic 28%, cascade 28%, the model 32% — random 30.4%), so a highlighted frame
   would be advice that makes you choose *worse* than by pointing blindly. The frames are
   **sorted** by sharpness, which is what a ranking honestly is, and the caption says so.

**Every group says which tier it is in**, on one line above its frames, with the reasoning
behind a *why* fold. A suggestion on one pair and none on the next is a rule, not chance —
and the rule follows from whether it is **one picture**, never from the file size, which is
why two frames of different weight can sit there with nothing suggested.

Ticks are **checkboxes, not radios**: a burst of five can hold three frames worth keeping,
and you may keep as many as you like. Tick *"don't delete this group"* to skip a group, then
click **Save all choices** once (no per‑group clicking). **A group you ticked nothing in
keeps every frame** — that is the third tier's default. On the next sort/copy, the frames
you did not tick are routed to a `_delete` folder (recoverable) — or use the per‑photo
**Delete** button / **Delete duplicates** to send them to the OS recycle bin
immediately.

Real output on the synthetic collection from §7 (after `sorta phash`):

```
$ sorta dupes -c config.yaml
paris_01_copy.jpg
  -> duplicate of paris_01.jpg

Total: 1

$ sorta dupes --near -c config.yaml
A group of 2 similar:
  paris_02.jpg  (7424 bytes)
  paris_02_edited.jpg  (5908 bytes)
A group of 2 similar:
  person_a_1.jpg  (14742 bytes)
  person_a_2.jpg  (14742 bytes)

Groups: 2 (Hamming threshold: 5)
```

`paris_02_edited.jpg` is a genuinely recompressed/resized copy of `paris_02.jpg` —
exactly the "same photo, edited or re‑exported" case perceptual hashing is for. The
second group is a false‑but‑instructive positive: our two placeholder face images are
pixel‑for‑pixel identical (we generated them from the same procedure), so pHash
correctly calls them near‑duplicates even though `sorta faces` treats them as unrelated
files (no faces detected in either). On a real collection two different photos of the
same person are usually *not* near‑duplicates — pHash compares whole‑image similarity,
not identity.

---

## 11. People & face clusters

Face detection produces **clusters** (groups of the same face). Before person
sorting is meaningful, name the clusters:

- **UI → People tab:** each cluster shows sample faces; type a name and **Name** it;
  select two clusters and **Merge** if they're the same person.
- **CLI:** `sorta faces label <cluster_id> "Mom"`, `sorta faces merge <src> <dst>`,
  `sorta faces sheet <cluster_id> out.html` (contact sheet to identify a cluster).

Once named, `sorta sort --by person` (or a person **album**, §13) uses the names.

`sorta faces` needs `--faces` on `sorta run` / "Detect faces" ticked in the UI (§8) —
it doesn't run on a base pipeline. Real output from §7's synthetic collection:

```
$ sorta faces -c config.yaml
Detection: 12 files, 0 faces, 12 without faces, 0 errors
Clusters: 0 (faces in clusters: 0, noise: 0, names kept: 0)
```

Genuinely zero — buffalo_l is trained on real photographs and correctly does not fire
on our synthetic placeholder images (flat vector shapes, not real facial texture).
That's expected, not a bug in Sorta or in this guide: point `sorta faces` at an
actual photo collection and it detects real faces. Once it has (a real run, not this
synthetic one, would print something like `Detection: 340 files, 512 faces, 8 without
faces, 0 errors` / `Clusters: 6 (faces in clusters: 480, noise: 32, names kept: 0)`), naming
and sorting are exactly the commands above — `sorta faces label 3 "Mom"` names cluster
`3`, then `sorta sort --by person --dest … --apply` files that person's photos under
`<dest>/Mom/`.

---

## 12. Events

Events group photos by time gaps and city. `sorta events` (re)builds them:

- Small clusters (below `events.min_event_size`) are not turned into events.
- Same‑city sessions within `events.trip_merge_gap_hours` merge into one trip.
- Name = date range + localized city (e.g. `2023-11-29..12-02 Sochi`).

Manual control:
- `sorta events add "Conference" 2025-05-21 2025-05-23` — a manual event over a date
  range (survives recompute).
- `sorta events rename <event_id> "IEEE conference Tokyo"` — a manual name.

`sorta events` needs `--events` on `sorta run` / "Detect events" ticked in the UI
(§8). Real output from §7's synthetic collection (7 Paris files clear the default
`min_event_size` of 5; the 4‑file Tokyo day doesn't):

```
$ sorta events -c config.yaml
Events: 1 automatic (7 files, names kept: 0), 0 manual (0 files)
```

---

## 13. Albums

An **album** collects a specific slice — one person, one event, every animal, or the
answer to a query in words — into its own named folder, without disturbing the canonical
city structure.

```bash
# All photos of "Mom", as hardlinks (default), preview then apply:
sorta album person "Mom" --dest /path/to/albums
sorta album person "Mom" --dest /path/to/albums --apply

# "Mom" but only in Barcelona:
sorta album person "Mom" --where "city=Barcelona" --dest /path/to/albums --apply

# A specific event with a custom folder name, as copies:
sorta album event "2025-05-21..05-23 Tokyo" --dest /path/to/albums \
      --name "IEEE conference Tokyo" --copy --apply

# Every frame with an animal — NO selector: the collection has exactly one animal
# slice (§24):
sorta album animal --dest /path/to/albums --apply

# An album from a query in words (§23) — ask in English:
sorta album query "cake" --dest /path/to/albums --apply

# A classifier bucket (§14) — products, screenshots or memes, no selector:
sorta album product --dest /path/to/albums --name "Products" --apply
sorta album screenshot --dest /path/to/albums --apply
sorta album meme --dest /path/to/albums --apply

# A quality slice of the Review workspace (§22) — no selector either:
sorta album blurred --dest /path/to/albums --apply
sorta album eyes_closed --dest /path/to/albums --apply
sorta album low_resolution --dest /path/to/albums --apply

# The face slices (§6) — also without a selector: the collection has exactly one of
# each. Every frame a face was found on, the group photographs, the portraits:
sorta album people --dest /path/to/albums --apply
sorta album group --dest /path/to/albums --apply
sorta album portrait --dest /path/to/albums --apply
```

- **Slices without a selector**: `animal`, `product`, `screenshot`, `meme`, `blurred`,
  `eyes_closed`, `low_resolution`, `people`, `group`, `portrait`. There is nothing to choose inside them
  — the collection has exactly one products bucket and exactly one blurred list — so `sorta album <kind> --dest …` is the whole command, and the folder is named
  after the slice unless `--name` says otherwise.
- **`person` / `event` / `query`** require the selector, because the selector *is* the
  subject of the album (a person's name, an event's name, the words themselves). A
  missing one is an **error**, not "the whole collection": an album quietly gathered
  from everything is indistinguishable from a correct one.
- **`document` is not an album kind**, and no class listed in `vlm.exclude_classes` is:
  that bucket is passports, medical forms and bank papers. It keeps its counter and gets
  neither a preview nor a folder — assembling one in a single click is exactly what the
  key exists to prevent. Move a class *into* `vlm.exclude_classes` and its album goes
  with its preview. Emptying `vlm.exclude_classes` does **not** hand out a document
  album: that key decides what is shown, never that a folder of somebody's passports may
  be assembled in one click. The refusal comes **from the route** and is put into words —
  in the UI that bucket keeps its album row, the button is out of reach and the reason
  stands beside it: a hidden button would forbid nothing, and a request sent past the
  interface would gather the folder all the same.
- **`blurred` gathers the first page, not the whole tail.** It gathers what the Review
  workspace lists — the frames the ranking opens with, down to `features.blur_review_max`
  — and never everything below it: the point of that slice is that the decision is taken
  by eye, on what was shown.

- Default mode is **link** (hardlink, ~0 extra space; a photo can appear in several
  albums *and* in the city structure).
- **`--copy`** makes independent copies; **`--move`** *removes the files from the
  general pool* (prints a warning). A photo with **2+ named people** cannot be moved
  into one album (ambiguous) — those are blocked; use link/copy.
- In the UI, use **Collect into folder** — and **every** slice has it: the word search, a
  pinned query, the face slices (With people, Group, Portraits), Animals, the
  People/Events cards, the classifier buckets and the quality slices of **Review**. It is
  the same row everywhere: mode, a **folder name**, a destination, **"Selected only (N)"**
  and the button. Tick the frames on the cards and exactly those go into the folder; tick
  nothing and the whole slice does. The marking buttons ("Return to photos", "To trash")
  stay in their own block — one movement never both gathers and deletes.

Real output — collecting the Paris event from §12 into an album, as copies:

```
$ sorta album event "2023-06-10..06-11 Paris" --dest albums --copy --apply -c config.yaml
album event '2023-06-10..06-11 Paris' --apply [copy]: 7 files -> …\albums\2023-06-10..06-11 Paris
Album 2023-06-10..06-11 Paris: 7 exported, 0 errors. Undo: sorta undo

$ find albums -type f
albums/2023-06-10..06-11 Paris/paris_01.jpg
albums/2023-06-10..06-11 Paris/paris_02.jpg
albums/2023-06-10..06-11 Paris/paris_02_edited.jpg
albums/2023-06-10..06-11 Paris/paris_03.jpg
albums/2023-06-10..06-11 Paris/paris_04.jpg
albums/2023-06-10..06-11 Paris/paris_05_nogps.jpg
albums/2023-06-10..06-11 Paris/person_a_1.jpg
```

Because we passed `--copy`, these are independent files — `sorta undo` here removes
only the album copies, never touching the originals (see §15).

---

## 14. Junk, screenshots & documents

`sorta junk` classifies each photo so sorting can route non‑memories out of your
city/person/event folders:

- **`screenshot`**, **`meme`** → `_Unsorted/junk/…`. Files in a `Screenshots/`
  folder are detected by folder name too.
- **`document`** (passports, receipts, forms, medical papers…) → `_Documents/` — a
  **review folder**, *not* junk. Detection combines CLIP with a **text‑density**
  signal (documents are text‑dense; beaches and product shots are not).
- **`product`** (an item photographed for sale: a listing shot, a marketplace frame)
  → `_Products/` — also a **review folder**, neither junk nor a memory. This class
  comes from the **deep VLM tier only** (§8): the fast tier does not produce it at
  all, and there such frames stay `photo` or end up in `_Documents/`. On a live
  collection that is every tenth frame — 2,202 out of 24,196.

`_Documents/` deliberately **over‑collects** (a real photo landing there is easy to
pull out; a real document leaking into your city memories is worse). Review it
manually.

These buckets are easier to review from the web UI: the **Utility frames** slice (§6)
shows them side by side, returns the frames you tick back into the normal layout in
bulk, and **renders no thumbnails for documents** — deliberately, because that bucket
is where personal papers are.

**Why "utility frames".** A photograph of a shop receipt is personal. A screenshot of
a conversation with your wife is personal. A passport is more personal than either.
None of them is a photograph taken *for memory*, and that is a different thing — which
is why the slice is named after it. The distinction is not academic: a name that reads
as "junk, select everything, delete" is expensive here, because about a fifth of what
is in the slice are documents that must not be deleted. In the web app those cards are
marked out, and the note above the grid says so before you select anything.

**How reliable each bucket is.** Four buckets under one name are four different
measurements, so the slice as a whole names no percentage and each bucket names its
own:

| bucket | precision | recall | measured |
|---|---|---|---|
| `product` | 78% | 81% | 2026‑08‑03, 999 frames |
| `screenshot` | 59% | 83% | 2026‑08‑03, 350 frames |
| `document` | — | — | not measured |
| `meme` | — | — | not measured |

Every third "screenshot" is an ordinary photograph and every fifth "product" is not a
product; for documents and memes nobody has counted yet, and the app says exactly that
rather than borrowing a neighbour's number.

**`screenshot` is an opinion, so look the list over.** The number above was predicted
from a sample of 350 frames and then confirmed by a live run: switching
`features.junk_rescue` on added **441 frames** to that bucket (1 782 against 1 341), and
41% of what the rescue adds is an ordinary photograph — about **181 personal pictures**
that leave the city layout for a list most people read as "these are your screenshots"
and never open. Nothing about the verdict was changed for that (the threshold is a
separate decision); what changed is what the slice says and how it is ordered. In the web
app the bucket opens as **a list from the frames the model is surest of down to the ones
it doubts**, so you can read from the top and stop where the resemblance ends, and the
caption states the 59% before you select anything. Return what does not belong there —
tick the cards and press "Return to the layout": at this precision that is an ordinary
step of the work, not the repair of a rare mistake, and the frames go straight back into
the city layout while `media_class` keeps the model's verdict.

**This is not the same thing as `_Unsorted/not_personal/`.** That folder holds
downloaded films and series, recognised by the *file name* (`S01E05`, `1080p`, a rip
group) at indexing time — the `files.not_personal` flag, a question about where a file
came from. The Utility frames slice is a question about what is *in* the frame,
answered by the `sorta junk` stage. Different stages, different folders (`_Products/`,
`_Documents/`, `_Unsorted/junk/`), and no overlap: on a live collection of 38,485
files the flag marks three of them.

> **Privacy:** documents may contain personal data. Sorta processes them **locally**
> and never uploads them (unless you enable an online provider). See §15.

Real output on §7's synthetic collection — the one photo saved under `Screenshots/`
is picked up by the folder‑name heuristic, the rest classify as ordinary photos:

```
$ sorta junk -c config.yaml
Classification: 12/12 processed (photo: 11, screenshot: 1)
```

---

## 15. Safety, undo & privacy

- **Have a backup first.** Everything in this section is design, and design is not a
  guarantee. Before the first `--apply` against a collection you cannot replace, have
  a copy of it somewhere Sorta cannot reach — that advice applies to every tool that
  moves files, this one included.
- **Dry‑run by default** — nothing moves until `--apply`.
- **A summary before the start (web UI)** — the layout button first opens a dialog
  with the numbers: where to, move or copy, how many files into how many folders and
  at what size, how many of them are already in the destination, and how many go into
  `_Products/` and `_Documents/`. An empty plan says exactly that: there is nothing to
  lay out.
- **A Cancel button while it runs** — a layout can be stopped without waiting for the
  end: the file in flight is finished whole, the rest are left alone, and the result
  says how much did get sorted. What was sorted rolls back from the Moves tab.
- **Move journal** — every operation is recorded *before* it happens.
- **Undo** — `sorta undo` reverses the last batch (`--batch <id>` for a specific
  one). For copy/link batches, undo deletes the copies/links, never the originals. In
  the web UI the **Roll back** button on the **Moves** tab does the same — with a
  confirmation, a progress line and a cancel button of its own; an interrupted
  rollback continues when you press it again.
- **Running it again does not duplicate anything** — a second layout into the same
  destination recognises the files the previous one copied there (by content, not by
  name) and skips them instead of dropping a `_1` copy next to them. The suffix stays
  where it belongs: on a *different* file that happens to share a name.
- **Hash‑verified, never overwrites** — blake3 checked before moving; name conflicts
  get `_1`, `_2`.
- **Originals untouched with copy/link.** With move, files relocate but content and
  EXIF are unchanged.
- With the default offline naming settings, Sorta never sends your images to a remote server.
- Online geocoding sends rounded GPS coordinates to Nominatim. With `naming.provider: local_vlm`, sample frames go to the Ollama server at `naming.vlm_base_url`. A remote address can send photos off your computer. [SECURITY.md](../../SECURITY.md)
- The web UI binds to `127.0.0.1` only.

---

## 16. Full command reference

```
sorta index [DIR] [--exclude-dir NAME]
                                  Scan sources (or DIR) → metadata, hashes, exact dupes;
                                  --exclude-dir keeps a subfolder out of the scan (§21a)
sorta index --refresh-exif        Re-read metadata of already-indexed files (§17)
sorta run [--src DIR] [--faces/--no-faces] [--events/--no-events] [--deep/--no-deep]
          [--geo offline|online] [--pets/--no-pets] [--by city|person|event] [--dest DIR]
                                  Base pipeline (index→geo→landmarks→classify→junk); --src
                                  overrides config sources for this run; --faces/
                                  --events opt into the slow stages (default: off,
                                  independent of each other); --deep/--geo/--pets
                                  override config.yaml for this run only (§8, §24); with
                                  --by, also prints a dry-run plan at the end
sorta geo                         Resolve places (GPS + session inference)
sorta landmarks                   Visual place guess for GPS-less scenes (conservative)
sorta faces [--rescan] [--limit N]     Detect faces + cluster people; --rescan redoes
                                  files already processed, --limit N caps that rescan
                                  at the first N files (only together with --rescan)
sorta faces label <cluster> <name>    Name a cluster
sorta faces merge <src> <dst>          Merge two clusters (same person)
sorta faces sheet <cluster> <out.html> Contact sheet to identify a cluster
sorta events                      (Re)build events
sorta events add <name> <from> <to>    Manual event over a date range
sorta events rename <id> <name>        Manual event name
sorta classify                    Verdicts only (photo/screenshot/meme/document/product),
                                  the half of the junk stage that runs BEFORE faces so
                                  that faces are not looked for in screenshots (§8)
sorta junk [--pets/--no-pets]      Frame quality, animals, search index — and the
                                  classification above when run on its own; --pets
                                  overrides config for this run (§24)
sorta phash                       Perceptual hashes (for near-duplicates)
sorta stats                       Index coverage (GPS, date sources, duplicates)
sorta dupes [--near]              List exact / near duplicates
sorta search "<words>" [--limit N] [--words]
                                  Find frames by words: the CLIP ranking, best first
                                  (§23). --limit N is how many lines to print. A string
                                  that is the NAME of a person you have labelled gives
                                  that person's frames instead — an exact list, not a
                                  ranking; --words asks for the ranking anyway
sorta sort --by MODE [--dest DIR] [--apply] [--copy|--move]
           [--where …] [--dedupe] [--delete-worse-dupes] [--exclude PATH] [--thumbnails]
                                  Plan/apply a sort (dry-run without --apply)
sorta album person|event|query <selector> --dest DIR [--copy|--move] [--where …] [--name N] [--apply]
sorta album animal --dest DIR [--copy|--move] [--where …] [--name N] [--apply]
sorta album product|screenshot|meme --dest DIR [--copy|--move] [--where …] [--name N] [--apply]
sorta album blurred|eyes_closed|low_resolution --dest DIR [--copy|--move] [--where …] [--name N] [--apply]
sorta album people|group|portrait --dest DIR [--copy|--move] [--where …] [--name N] [--apply]
                                  Collect a slice into a named folder (hardlink by
                                  default); only person/event/query take a selector,
                                  every other kind is a single slice (§13, §6)
sorta undo [--batch ID]           Reverse the last (or a specific) batch
sorta reset [--yes|-y] [--clear-geo]
                                  Wipe the index (DB) and start over — leaves your
                                  photos and any already-sorted folders untouched
                                  (names of people/events and dup decisions are lost).
                                  The online-geo cache survives unless --clear-geo
sorta relocate --from OLD --to NEW [--apply]
                                  Point the index at a moved collection: swaps one
                                  path prefix for another, keeps every row id (and so
                                  the names of people and the manual marks), touches
                                  no file. Dry-run without --apply (§17)
sorta ui [--port 8756]            Local web app (Overview / Review / Layout / Slices / Moves)
sorta doctor                      Environment check: torch/onnxruntime, GPU, geo data,
                                  log path, preview cache path (§3.5)
sorta cache [--clear] [--clear-geo] [--models] [--clear-models] [-y|--yes]
            [--preview-max-gb N]
                                  Caches: preview size or deletion (§18); --clear-geo
                                  drops the cached online-geo answers, --preview-max-gb
                                  sets the cache ceiling for this invocation
                                  (0 = no ceiling); --models lists the downloaded model
                                  weights with their sizes and --clear-models removes
                                  them after a question, --yes answers it in advance
                                  (§20a)
sorta --install-completion        Install shell completion for `sorta`
sorta --show-completion           Print the completion script without installing it
```

Every command takes `-c/--config <path>` (default `config.yaml`) — except
`sorta doctor`, which reads no config at all.

---

## 17. Maintenance & diagnostics

Three commands that are not part of the pipeline but come up in day‑to‑day use.

### `sorta doctor`

Run `sorta doctor --full` for offline checks of the media tools and small PyTorch and ONNX calculations. Add `--json` to print only the shareable verdicts. `sorta doctor --json` alone skips the calculations. In Settings, open Doctor and start the check explicitly. Review the report before copying it. Nothing is sent automatically. A successful test does not verify each photo model.

The install/environment check described in §3.5: torch and onnxruntime devices, the
bundled geo database, the run‑log path and the preview‑cache path. Run it after every
install or profile change, and first whenever something is unexpectedly slow.

### `sorta index --refresh-exif`

Re‑reads the metadata of files **that are already in the index**, without reindexing
them. The summary line has this shape (`<…>` are the counters of your run):

```
$ sorta index --refresh-exif -c config.yaml
Re-read: <N> files, <N> updated; coordinates recovered: <N>, capture dates: <N>; without EXIF: <N>, errors: <N>
New coordinates appeared — re-run: sorta geo (and sorta events)
```

(*"Re‑read: N files, N updated; coordinates recovered: N, capture dates: N; no EXIF:
N, errors: N"* — the second line only appears when coordinates actually came back.)

- **Why it exists.** A plain `sorta index` skips those files on purpose: it compares
  path + size + mtime, and none of them changed. If the *reader* improved — a Sorta
  update that fixed metadata extraction — a normal run will never revisit them.
- **When to run it.** After an update whose notes mention EXIF/metadata reading, or
  whenever `sorta stats` shows fewer files with GPS or EXIF dates than you expect.
- **What it touches.** GPS, camera make/model, dimensions, capture date and
  orientation only. Hashes, pHashes and duplicate marks are **left alone** — the file
  content did not change, only what could be read out of it. Files are never read
  whole and nothing is re‑hashed.
- **Afterwards.** New coordinates mean places have to be resolved again: run
  `sorta geo`, and `sorta events` too if events matter to you. The command prints
  that reminder itself when it actually recovered coordinates.

### `sorta cache`

Reports the preview cache (§18), or clears it:

```
$ sorta cache -c config.yaml
Preview cache: C:\Users\you\AppData\Local\sorta\previews
  files: 34887, size: 12.60 GB
  ceiling: none set (imaging.preview_cache_max_gb)

$ sorta cache --clear -c config.yaml
Preview cache removed: C:\Users\you\AppData\Local\sorta\previews
```

`--preview-max-gb N` sets the cache ceiling (§18) for this invocation without touching
`config.yaml`: `sorta cache --preview-max-gb 40` reports the size against 40 GB, and
`--preview-max-gb 0` takes off a ceiling the config had set. The zero has to be spelled
out — it is the value that means "no ceiling".

Deleting the cache is safe at any moment: it is lazy and rebuilds itself, one frame
at a time, in whichever stage next needs that frame. The only cost is that those
frames get decoded from the originals once more.

### `sorta relocate`

The index is incremental **by path** — an absolute one, normalised when the file was
first seen. A drive letter that changed, a folder that was renamed, an external disk
mounted somewhere else therefore make every file look new. Running `sorta index` then
repeats the whole pipeline and, because the rows are new rows, **the names you gave to
people and every manual mark are lost with the old ones**. The photographs are never in
danger; the hours and the typing are.

```bash
$ sorta relocate --from D:/Photos --to E:/Photos
relocate: D:/Photos -> E:/Photos
38485 values in 3 columns would move
  files.path: 38485
  ...
nothing written — run it again with --apply
```

Nothing is written until `--apply`, and then it is one transaction: every column or
none. `--apply` refuses when the new prefix does not exist, when nothing matched the old
one (a typo, most likely), and when the move would put two rows on one path.

The match is on a path-component boundary, so `--from /photos` leaves `/photos-backup`
alone, and the separator style each row was written in is kept.

`sorta index` also stops before it walks anything when the database holds rows and not
one of the source folders exists — that is this situation, and reindexing from scratch
is the expensive wrong answer to it.

---

## 18. Preview cache

**What it is.** Each frame is decoded **once**. The result — a downscaled JPEG,
1536 px on the long edge — is written to a shared cache directory, and every later
stage (pHash, CLIP, OCR, the deep VLM tier, UI thumbnails) reads that small copy
instead of decoding the original again.

**Why.** Decoding is what those stages actually spend their time on. A full HEIC
decode costs ≈470 ms; the same frame out of the preview cache costs single‑digit
milliseconds (≈8 ms). The same photo used to be decoded three to five times per run,
because the stages run one after another.

**Where it lives.**

| OS | Path |
|---|---|
| Windows | `%LOCALAPPDATA%\sorta\previews` |
| Linux | `~/.cache/sorta/previews` |

**How much space it takes: budget ≈150 KB per photo, and expect gigabytes.** That is
the design figure for a 1536 px q88 JPEG; detailed frames run larger. A real cache
measured here held 34,887 previews in **12.60 GB** (≈360 KB each), so on a collection
of tens of thousands of photos this is several gigabytes of disk, not a rounding
error. It is a user‑level cache, never written inside your photo collection, and
`sorta cache` tells you the current size at any time (§17).

**Small images are never cached.** If the source is already no larger than
`preview_max_edge`, a preview would be a copy rather than a saving, so it is skipped —
a collection of screenshots costs nothing here.

**Configuration** — the `imaging:` section of `config.yaml`:

```yaml
imaging:
  preview_cache: true     # false → every stage decodes originals again
  # preview_dir: D:/sorta-previews   # default: see the table above
  preview_max_edge: 1536  # long edge of the cached JPEG
  preview_quality: 88     # JPEG quality of the cached copy
  # preview_cache_max_gb: 40   # ceiling in GB; 0 (the default) means none
```

`imaging.preview_max_edge` is the long edge of the cached JPEG, and it covers every
consumer with headroom (OCR asks for 1280, the VLM 896, CLIP 448, pHash 96).
`imaging.preview_quality` is the JPEG quality: at 88 a frame weighs about 150 KB and is
visually indistinguishable from a full decode at these sizes.

Each key has an environment variable of the same shape — `SORTA_PREVIEW_CACHE`,
`SORTA_PREVIEW_DIR`, `SORTA_PREVIEW_MAX_EDGE`, `SORTA_PREVIEW_QUALITY`,
`SORTA_PREVIEW_MAX_GB` — and the variable **wins** over `config.yaml` when both are
set.

**A ceiling: `imaging.preview_cache_max_gb`.** The default is `0` — no ceiling, and
the cache grows for as long as the disk allows. That is deliberate: the cache pays for
itself on every full run, so the answer to a full disk is to **bound the cache, not to
switch it off**. Switching it off puts the decode of the original back into every
stage — 336 ms a frame instead of 73.

With a ceiling set and the cache over it, the previews that have gone **longest
without being read** are deleted, and only as many as it takes to fit. Not the oldest:
a preview later stages keep reading is cheaper to keep than to decode again. The
directory is never emptied wholesale — the only reason to delete a file is that the
total does not fit.

The size is checked **every 512 previews rather than on each write**, because the
check walks the whole directory and that is tens of thousands of files. Between checks
the cache can exceed the ceiling by roughly 75 MB, which is nothing against any
ceiling worth setting.

To pick a number: about 150 KB a photo, so ~45 GB at 300 000 frames and ~75 GB at half
a million. `sorta cache` prints the current size and the ceiling (§17); the "Process"
tab of `sorta ui` shows the same, and the settings column changes the value without a
restart.

**Video goes into this cache too.** A frame is extracted from the clip and stored
beside the photo previews: 68% of the videos in a real collection turned out to be
HEVC, which browsers do not play, so a frame is the one thing that shows the same
everywhere. No pipeline stage decodes video at all — these previews exist for the
interface.

```yaml
imaging:
  # video_previews: true   # false → clips get no tile in the UI
  # video_workers: 4       # frame-extraction threads
  # video_frames: 6        # frames in the lightbox filmstrip; 1 → a single tile
```

`imaging.video_previews` switches these tiles on or off entirely, `imaging.video_workers`
sets the number of extraction threads, and `imaging.video_frames` is the filmstrip in
the lightbox: one frame says what the clip is, six say whether it is yours and where it
was shot. The strip is built in one pass and only once the lightbox is actually opened.
The environment variables are `SORTA_VIDEO_PREVIEWS`, `SORTA_VIDEO_WORKERS`,
`SORTA_VIDEO_FRAMES`.

---

## 19. The run log

Nothing of a long run survives on the console — `sorta ui` in particular lives for
hours in a background window nobody watches. Every command therefore also writes a
log file.

| OS | Path |
|---|---|
| Windows | `%LOCALAPPDATA%\sorta\logs\sorta.log` |
| Linux | `~/.cache/sorta/logs/sorta.log` |

It rotates at **5 MB, keeping 5 files** (`sorta.log.1` … `sorta.log.5`), so it cannot
grow without bound. A pipeline run (`sorta run`) and every `sorta ui` start also write
an environment header (Sorta and Python versions, platform, where the `sorta` package
was imported from, GPU state, geo data, working directory) — the same facts
`sorta doctor` prints, recorded at the moment of the run.

**Stage timings.** Every stage of a pipeline run (`sorta run` or the UI **Process**
button) writes a machine‑greppable pair of lines with a stable
`stage=<name> … elapsed=<seconds>` shape, so a profile of a run can be read without
parsing prose. A real profile from a run on 2026‑07‑25:

```
2026-07-25T23:37:10.345 INFO sorta.runlog [Thread-23 (_run_pipeline)] stage=index started
2026-07-25T23:37:43.854 INFO sorta.runlog [Thread-23 (_run_pipeline)] stage=index elapsed=33.509
2026-07-25T23:37:43.855 INFO sorta.runlog [Thread-23 (_run_pipeline)] stage=geo started
2026-07-25T23:37:47.727 INFO sorta.runlog [Thread-23 (_run_pipeline)] stage=geo elapsed=3.872
2026-07-25T23:37:47.727 INFO sorta.runlog [Thread-23 (_run_pipeline)] stage=landmarks started
2026-07-25T23:41:34.228 INFO sorta.runlog [Thread-23 (_run_pipeline)] stage=landmarks elapsed=226.501
2026-07-25T23:41:34.229 INFO sorta.runlog [Thread-23 (_run_pipeline)] stage=junk started
2026-07-26T00:10:34.736 INFO sorta.runlog [Thread-23 (_run_pipeline)] stage=junk elapsed=1740.508
2026-07-26T00:10:34.736 INFO sorta.runlog [Thread-23 (_run_pipeline)] stage=phash started
2026-07-26T00:26:09.900 INFO sorta.runlog [Thread-23 (_run_pipeline)] stage=phash elapsed=935.164
```

Read straight off: `junk` took 29 minutes and `phash` 15.6 — together 91 % of the
49‑minute run — while `index` (33 s) and `geo` (4 s) are noise. That is where to point a
`--extra gpu` install, `naming.clip.decode_workers` or `naming.ocr_workers` (§21), and
it is also how you tell "it hung" from "it is in the slow stage".

Other shapes of the same line: `stage=<name> failed elapsed=…` (with the traceback
after it) and `stage=<name> interrupted (…) elapsed=…` for a cancelled run — pressing
**Cancel** in the UI is not an error. A stage that reports a count also appends
` processed=<n> rate=<n>/s`.

**Overrides.**

- `SORTA_LOG_FILE=<path>` — write the log somewhere else.
- `SORTA_LOG_LEVEL=DEBUG|INFO|WARNING|ERROR` — the level of the **file** sink
  (default `INFO`).

The file level is independent of the console one: `log_level` in `config.yaml`
controls only what the console prints (default `WARNING` — warnings and errors), while
the file keeps the `INFO` detail including the stage timings. Turning the console
quiet does not make the log file quiet.

---

## 20. Offline models

The ML models (CLIP, easyocr, and the VLM tier if you use it) are downloaded **once**.
After that Sorta needs no network for them at all — which is what "local by default"
has to mean in practice.

The switch is automatic: as soon as the Hugging Face cache holds at least one
downloaded model, Sorta starts every command with offline mode on
(`HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE`), so no stage phones the Hub to check a
revision for weights that are already on disk. A fresh machine with an empty cache is
left alone, so the first download still works.

- `SORTA_ALLOW_MODEL_DOWNLOAD=1` turns the automatic switch **off** — use it when you
  need to fetch a *new* model on a machine that already has others cached (e.g.
  enabling the VLM tier for the first time).
- If you set `HF_HUB_OFFLINE` or `TRANSFORMERS_OFFLINE` yourself, Sorta never
  overrides your value.

Note that face detection (insightface/`buffalo_l`) keeps its own cache in
`~/.insightface/models` and is not affected by these variables.

---

## 20a. Removing Sorta, and what it leaves behind

Uninstalling the program removes the program. Everything else it put on the disk stays
until you say otherwise, and it is worth knowing where, because none of the folders is
named after Sorta:

| What | Where | Roughly |
|---|---|---|
| Your work | `%APPDATA%\sorta` — `config.yaml`, `sorta.db` | tens of MB |
| Logs and previews | `%LOCALAPPDATA%\sorta` (`~/.cache/sorta` elsewhere) | ≈150 KB per photo |
| Model weights | `~/.cache/huggingface/hub` | 1.6 GB (CLIP), 1.4 GB (multilingual), 7 GB (VLM) |
| Model weights | `~/.insightface/models` | 0.4 GB (`buffalo_l`) |

**The Windows uninstaller asks.** It is reached from the **Uninstall Sorta** item in the
Start menu, beside **Sorta** and **Sorta setup** — Inno writes the uninstaller into the
install directory, where nobody looks. It states what each of those two groups weighs on
*this* machine and offers them as two separate ticks, **both empty by default** —
uninstalling a program is not a request to delete somebody's data. A silent uninstall
(`/VERYSILENT`) has nobody to ask and therefore deletes nothing. Your photographs are
never touched under any tick: Sorta only ever moved them, and the folders they were
moved into are yours.

**Anyone who installed from a checkout has no uninstaller**, so the same job is done by
the commands:

```bash
sorta cache --models          # what is downloaded, path by path, with sizes
sorta cache --clear-models    # remove it, after a question with "no" as its default
sorta cache --clear           # the preview cache (§18)
sorta reset                   # the index — names of people, events, duplicate decisions
```

`sorta cache --models` prints something like:

```
Downloaded models (from the tier catalog):
  buffalo_l: C:\Users\you\.insightface\models\buffalo_l — 0.33 GB
  ViT-L-14: C:\Users\you\.cache\huggingface\hub\models--timm--vit_large_patch14_clip_224.openai — 1.71 GB
Would free: 2.04 GB
```

Three rules that make this safe to run on a machine that is not only yours:

- **only the models Sorta's own tier catalog names** are removed, one directory at a
  time. `~/.cache/huggingface` and `~/.insightface` are shared with every other program
  built on the same libraries, and anything else in them is left exactly as it was;
- **links are removed as links.** If one of those directories is a junction or a symlink
  — a perfectly normal way to keep 10 GB of weights on another drive — the link goes and
  the target stays. A model found *behind* a link is reported and not touched at all,
  because what is behind it belongs to whoever put it there;
- **the size is stated before the deletion**, and it is the size that is actually freed:
  a link counts as nothing, because removing it frees nothing.

The weights come back by themselves: the first run that needs one downloads it again
(§20). That is the difference between this and `sorta reset` — nothing you decided is
lost here, only time and bandwidth.

`--yes` skips the question. It exists for the uninstaller, which has already asked, and
`-y` is its short form.

---

## 21. Configuration reference

Key sections of `config.yaml` (see `config.example.yaml` for the full template):

```yaml
sources: ["D:/Photos"]         # folders to scan (recursive)
database: "sorta.db"           # SQLite index path
language: ru                   # ru | en | ja — folder, UI and CLI-message language (default en)

index:
  min_file_size_kb: 5          # ignore tiny files
  workers: 8                   # parallel hashing
  exif_workers: 8              # parallel exiftool sessions (0/absent = auto min(8, cores))
  skip_dirs: [".thumbnails", "@eaDir", "$RECYCLE.BIN", "System Volume Information"]

geo:
  provider: offline            # offline (bundled GeoNames) | online (Nominatim/OSM)
  session_gap_hours: 6         # gap that splits GPS-inference sessions
  nominatim_url: "https://nominatim.openstreetmap.org"   # only if provider: online
  nominatim_user_agent: "sorta-photo-organizer"          # required by OSM policy
  cache_max_age_days: 180      # how long a cached online answer stays fresh (0 = never expire)

events:
  gap_hours: 6                 # gap that starts a new session
  trip_merge_gap_hours: 48     # same-city sessions within this merge into a trip
  min_event_size: 5            # smaller groups don't become events

sort:
  multi_person: primary        # multi-person photo → largest face's person
  exclude_dirs: []             # subfolders to skip during sort
  album_dir: null              # root for albums (default: _Albums next to the DB)
  report_dir: null             # where sort plans (CSV/HTML) are written (default: report_output/ next to the DB)

faces:
  min_face_px: 40              # ignore faces smaller than this
  det_threshold: 0.7           # detector confidence
  min_cluster_size: 5          # min faces per cluster (HDBSCAN)
  max_distance: 0.5            # cosine similarity threshold

naming:
  landmark_threshold: 0.85     # CLIP threshold for visual place (conservative)
  junk_threshold: 0.85         # CLIP threshold for screenshot/meme
  document_threshold: 0.9      # CLIP threshold for documents
  text_frac_document: 0.15     # text-area fraction above which a photo → document
  text_rescue_docscore_min: 0.3  # only run OCR on photos with this doc-score+
  ocr_workers: 4               # parallel OCR detectors (default min(4, cores))
  product_candidate_min: 0.4   # product-CLIP above this → the frame goes to the VLM tier
  clip:
    batch_size: 16             # GPU forward batch for CLIP
    decode_workers: 0          # CLIP decode threads; 0 = auto min(cores, 16)

vlm:                           # the local VLM runtime — shared by junk and event naming
  enabled: false               # deep VLM classification tier (needs the `vlm` extra);
                               #   same as `--deep` / the UI "Deep analysis" checkbox
  model: "Qwen/Qwen2.5-VL-3B-Instruct"
  workers: 4                   # frame-preparation threads (default min(4, cores))
  max_edge: 896                # the long edge of the frame the model sees

imaging:                       # the preview cache — see §18
  preview_cache: true
  preview_max_edge: 1536
  preview_quality: 88
  preview_cache_max_gb: 0      # 0 = no ceiling; otherwise evict down to the limit

log_level: WARNING             # console verbosity only; the run log stays at INFO (§19)
```

### The complete list of keys

Above are the ones people change most often. Below is everything else, by section. The
default given is the one that applies when the key is absent from `config.yaml`
entirely.

**`index:` — what gets indexed**

| Key | Default | What it does |
|---|---|---|
| `index.extensions` | three lists: `photo`, `raw`, `video` | Which extensions count as a photo, a RAW file and a video. A file whose extension is in none of the lists is not indexed at all. |
| `index.min_file_size_kb` | `5` | Smaller files are skipped — those are icons and artefacts, not shots. |
| `index.compute_phash` | `true` | Whether `index` computes pHash as it goes. With `false`, near-duplicates appear only after a separate `sorta phash`. |
| `index.phash_max_distance` | `5` | The Hamming distance below which two frames count as near-duplicates (§10). |
| `index.skip_dirs` | `.thumbnails`, `@eaDir`, `$RECYCLE.BIN`, `System Volume Information` | Service directories the walk never enters. To exclude **your own** folders, see §21a. |

**`dedup:` — which file of a duplicate group is the real one**

| Key | Default | What it does |
|---|---|---|
| `dedup.canonical_strategy` | `prefer_exif_then_largest` | Among exact duplicates the canonical file is the one that has EXIF, and the larger one when that ties. The rest are marked duplicates and stay out of the layout. |
| `dedup.keeper_max_frames` | `5` | How many frames of one group go into that question — the best N by sharpness; the rest are not shown and the answer applies to the whole group. Groups of a few dozen frames do occur, and a 3B model asked to compare 38 pictures answers nothing usable. |
| `dedup.keeper_min_group_size` | `3` | The smallest group worth asking the model about. `2` is every group; set `3` to pay only where the choice is genuinely unclear — on a **pair** of the same scene sharpness already compares the two frames honestly, and pairs are the large majority of groups (791 groups on the reference collection, 115 of them with three frames or more). |

**`geo:` — how a place is decided**

| Key | Default | What it does |
|---|---|---|
| `geo.session_gap_hours` | `6` | The time gap that separates shooting sessions. Within a session, a frame with no GPS takes its place from its neighbours in time. |
| `geo.nominatim_url` | `https://nominatim.openstreetmap.org` | The online geocoder's address. Your own server removes both the rate limit and the privacy question. |
| `geo.nominatim_user_agent` | `sorta-photo-organizer` | Required by OSM policy: the public service rejects requests without a meaningful User-Agent. |
| `geo.nominatim_timeout` | `10` | Timeout of a single geocoder request, in seconds. |
| `geo.cache_coord_digits` | `3` | How far coordinates are rounded for the cache key. Three digits is about 110 m, so neighbouring frames of one place ask the provider once. |
| `geo.cache_max_age_days` | `180` | How long a stored provider answer stays fresh; `0` never expires. The cache lives in the database and survives "Start over" (§18). |

**`events:` — how frames become events**

| Key | Default | What it does |
|---|---|---|
| `events.gap_hours` | `6` | The gap that starts a new shooting session. |
| `events.merge_gap_hours` | `18` | Adjacent sessions closer than this merge into one event, so an evening and the next morning of one trip do not drift apart. |
| `events.trip_merge_gap_hours` | `48` | Sessions within this span and `trip_merge_max_km` count as one trip. |
| `events.trip_merge_max_km` | `120` | The furthest the files' coordinates may lie apart for two sessions to still be one trip. Merging goes by coordinates rather than by city id: otherwise a trip through villages falls into pieces. |
| `events.min_event_size` | `5` | Smaller groups do not become events. |

**`faces:` — faces and clusters**

| Key | Default | What it does |
|---|---|---|
| `faces.min_face_px` | `40` | Faces smaller than this are not embedded: they yield no stable vector and only add noise to the clusters. |
| `faces.det_threshold` | `0.7` | The detector's confidence threshold. |
| `faces.min_cluster_size` | `5` | The minimum number of faces in a cluster (HDBSCAN); anything smaller stays noise. |
| `faces.max_distance` | `0.5` | The cosine distance threshold between embeddings inside a cluster. |

**`sort:` — how the layout is built**

| Key | Default | What it does |
|---|---|---|
| `sort.multi_person` | `primary` | A frame with several people goes to the person with the largest face. |
| `sort.exclude_dirs` | `[]` | Subfolders that are not laid out (their files stay where they are). |
| `sort.thumbnail_workers` | `0` (auto) | Threads building the thumbnails of the HTML plan. |
| `sort.album_dir` | `null` | The album root; by default `_Albums` next to the database. |
| `sort.report_dir` | `null` | Where `sort` writes its plans (CSV/HTML); by default `report_output/` next to the database. |
| `sort.drop_unlocalized_district` | `true` | Do not add the district segment when its name does not translate into the layout language — a folder called `498817` explains nothing. |

**`naming:` — classification thresholds and the naming providers**

| Key | Default | What it does |
|---|---|---|
| `naming.landmark_threshold` | `0.85` | The CLIP threshold for placing a frame by a landmark. Lowering it is dangerous: a wrong city is worse than no city. |
| `naming.landmark_group_min` | `5` | How many frames in a row must agree on one landmark before it is believed (corroboration, F75). |
| `naming.landmark_group_dominance` | `0.6` | The share of the group one landmark must hold to count as corroborated. |
| `naming.junk_threshold` | `0.85` | The CLIP threshold for `screenshot`/`meme`. |
| `naming.document_threshold` | `0.9` | The CLIP threshold for documents. |
| `naming.text_frac_min` | `0.08` | A frame CLIP called a document, but with less than this share of its area under text, goes back to being a scene — the false-positive gate. |
| `naming.text_frac_document` | `0.15` | A frame with more text than this counts as a document even where CLIP hesitated — the rescue for missed documents. |
| `naming.text_rescue_docscore_min` | `0.3` | OCR runs only on frames whose doc-score is at least this: text detection is expensive and clear scenes are not worth checking. |
| `naming.text_frac_downscale_px` | `1280` | The size a frame is reduced to before text detection. |
| `naming.product_candidate_min` | `0.4` | A frame whose product-CLIP score is above this goes to the deep VLM tier. The threshold is measured: from 0.4 to 0.7 the curve is flat, and raising it costs 10% of the time for lost findings. |
| `naming.clip_model` | `ViT-L-14-quickgelu` | The open_clip model. The `quickgelu` variant is required for the `openai` weights, otherwise the two mismatch. |
| `naming.clip_pretrained` | `openai` | Which weights to load for that model. |
| `naming.clip_batch_size` | `16` | The CLIP forward batch on the GPU. A weak lever: the path is bound by decoding, not by the forward pass (measured: 16 → 64 gained 2%). |
| `naming.clip_decode_workers` | `0` (auto `min(cores, 16)`) | CLIP decode threads — this is the real lever: 8 threads gave 61 frames/s, 20 gave 113. |
| `naming.max_samples` | `4` | How many frames of an event the naming model is shown. |
| `naming.vlm_base_url` | `http://localhost:11434` | The ollama address — used only with `naming.provider: local_vlm`. |
| `naming.vlm_model` | `llava` | The ollama model for that same provider. |
| `naming.vlm_timeout` | `120` | Timeout of an ollama request, in seconds. |

Older configurations that select the discontinued cloud naming service use the template instead. Choose `template`, `vlm` or `local_vlm` in `config.yaml`.

**`features:` — per-frame quality signals (F113, all off by default)**

| Key | Default | What it does |
|---|---|---|
| `features.landmarks` | `false` | Whether to run the **landmark stage** — CLIP over the bundled list of famous places, for the frames geo left without one. **Off by default since F222**, and the numbers are the argument: on a 26,137-frame collection it produced 143 places (0.55%, practically a single trip) for 1.6 GB of CLIP weights on the first run and ~4.3 minutes of every run after it. 45.3% of those frames have no GPS, but what rescues them is `session_inferred` and `trip_inferred` — 4,052 places between them, from neighbours and timestamps, with no model involved. With it `true` the stage is byte-for-byte the one that always ran; switching it off never touches the `visual` places a previous run already found, because the stage only selects rows geo left as `unknown`. Per run: `--landmarks` / `--no-landmarks`, or the “Recognise places by sight” checkbox on the run screen. A config that still holds the stage's settings (`naming.landmark_threshold`, `features.landmarks_verify` and the rest) while the stage is skipped is told so by the run, once, by name — the settings are never read as a request to switch it back on. |
| `features.pets` | `false` | Whether to look for animals. That is a question about an OBJECT in the frame, so it is asked of CLIP rather than the VLM: through the model it would have cost 4.3 hours over the collection, through the CLIP pass that already runs it costs minutes. |
| `features.pet_threshold` | `0.7` | The confidence threshold. **Measured** on 320 hand-labelled frames, sampled by score band and weighted back to the collection: at `0.7` it marks 805 frames at 92% precision and 54% recall; `0.6` marked 895 at 89% and 58%. Raising it further buys nothing — `0.85` has the same precision for nine points less recall. The scores are stored, so a different threshold needs no new pass. |
| `features.pets_verify` | `false` | Whether to **check each candidate with the local VLM** before the animal label is written: one question with three answers — a live animal, a picture of one (a drawing, a plush toy, a print, a statue), or no animal. It needs `features.pets` (it verifies what CLIP found, it does not search by itself) and it uses the same weights as the rest of the `vlm:` section, not a second model. The reason is that the errors left at 92% precision are the ones no threshold removes: CLIP compares a picture to a text as a whole and cannot tell a cat from a picture of a cat. The answer outranks the score — a frame scored 0.95 and answered "plush toy" is not an animal — while a frame the model could not answer about, or never reached, keeps exactly the label `features.pet_threshold` gives it. With this off a run is unchanged in every respect. |
| `features.pet_candidate_threshold` | `0.3` | Who is shown to the model when `features.pets_verify` is on — the second, much lower threshold. `0.7` above is high because nothing was checking CLIP's answer; once something is, the selection can be widened, and that is where the missing recall lives (about 466 animals sit below `0.3`). **Measured** on 500 random hand-labelled frames, scored by the rule the product itself applies: the bare `0.7` threshold marks 18 frames at 94% precision and 47% recall, the cascade at `0.5` marks 20 at 90% and 50%, the cascade at `0.3` marks 28 at 82% and 64%. `0.3` is the value the cascade exists for — seventeen points of recall for twelve of precision — and the check earns its place there: it removed 6 of the 11 false marks and lost no correct one. **Precision is deliberately lower than the bare threshold gives**; recall is what you are buying. Counted on the stored scores of a 19 757-photo collection at the measured 0.78 s per frame: `0.7` selects 805 frames (10.5 min), `0.5` — 993 (12.9 min), `0.3` — 1 331 (17.3 min), `0.2` — 1 679 (21.8 min), everything — 19 757 (4.3 hours). Ignored when the check is off. |
| `features.junk_rescue` | `false` | Whether to look for the **screenshots, photographed screens and receipts this stage has already filed as photographs**. A search by words put memes and screenshots at the top of its results while every row of the embedding table said `photo` — so those frames were not junk leaking into the index, they were a few percent of the "photographs" being misclassified, and they go into the city layout, the duplicates and the albums like ordinary pictures. They are found with a zero-shot query over the vectors `features.store_embeddings` already keeps: `junk_score = max(looks like a screenshot / meme / text / receipt) - max(looks like a photograph)`, written to `frame_quality.junk_score` for every photograph that has a vector (NULL without one). It costs no pass over any image — the vectors are on disk and the prompts are five short strings. **With the deep tier (`vlm.enabled`) off no verdict changes at all**: the score is stored, the candidates are counted, and the run is otherwise the one you had. With it on, the frames above the threshold below are shown to the model, and only the model's answer moves a verdict — a candidate it calls a photograph stays one. |
| `features.junk_rescue_threshold` | `0.02` | Who is shown to the model. Reviewed by eye on a 19 753-photo collection: `+0.05` selects 93 frames (0.5%) and they are junk outright; `+0.02` selects 955 (4.8%), and the band between the two still holds about 17% real photographs; `0.00` selects 5 688 (28.8%), where junk is down to single figures. This is a **selection** threshold and not a verdict: at about 85% precision, reclassifying by it directly would take some 150 living photographs out of the layout, which is exactly the mistake measured for the animal label — so the model gets the last word. 955 frames is ~12 minutes at the measured 0.78 s per frame. Read it off your own collection first: `python scripts/measure_junk_rescue.py` prints the distribution and what every threshold would select, before anything is switched on. |
| `features.detector` | `false` | Whether the animal label gets a **third tier: an object detector** (COCO, torchvision) over the candidates a query selects. It needs `detect.enabled` — its own master switch, not `vlm.enabled`, because a detector is not a VLM. It exists for **one measured slice out of three**: on 200 hand-labelled frames at confidence 0.5 the detector is 62% precision / 87% recall on animals, against 71% / 33% for the label the pipeline writes today (the animal row was re-measured on 500 frames and reads 78% / 69% at that same confidence — see `features.detector_threshold`; what did not move is the boundary between the three slices, which is what this table is kept for) — while on people it is 42% precision against ~100% from the face boxes (§6), and on food 20% / 15%, because COCO has no `food` class at all (it has a banana, a pizza, a sandwich). So people and food are deliberately **not** detected here. It is a cascade and never a pass: a full run of the detector over 22 096 photographs is 30.8 minutes at the measured 83.8 ms per frame, while the 4 000 candidates of the query cost 5.6 minutes. The answer overrides the CLIP label in **both** directions — an animal found where the score was too low is labelled, a frame CLIP called an animal with nothing on it loses the label — and every refusal (no stored vectors, no weights, an error on one frame) falls back to the label you already had, never to "no animal". What was found is stored with its class, confidence and box (table `detections`), so a "cats apart from dogs" slice is a query and not another pass. Needs `features.store_embeddings`: without stored vectors there are no candidates, and the stage says so instead of falling back to a pass over everything. |
| `features.detector_candidates` | `4000` | How deep into the query ranking the candidate list goes — the **one** number that decides what this costs, because the detector sees nothing else. **Measured** on 500 hand-labelled frames (36 animals), where the last figure is the share of the known animals that depth shows the detector at all: 500 candidates — 0.7 min — 25% ceiling; 1 000 — 1.4 min — 50%; 2 000 — 2.8 min — 83%; 4 000 — 5.6 min — 100%; 10 000 — 14.0 min — 100%. That ceiling bounds every recall below it: a frame the query never showed is not found at any threshold, and at 2 000 candidates 17% of the animals were out of reach in principle. `4000` costs **5.6 minutes** at the measured 83.8 ms per frame — 2.8 minutes more than the previous default, against the ~19 minutes the animal stage already spends on the VLM — and 10 000 buys nothing, the same ceiling for three times the time. `python scripts/measure_detector.py` prints this table for your own collection. |
| `features.detector_threshold` | `0.6` | The confidence at which a detected box counts as an animal. **Choose it from the table, not in advance:** `python scripts/measure_detector.py` prints precision and recall over a labelled sample of your own, next to what the current CLIP label scores on the same frames. On 500 hand-labelled frames: the CLIP label 94% precision / 47% recall; the detector at `0.50` — 78% / 69%; at **`0.60` — 86% / 69%**; at `0.70` — 86% / 67%. `0.60` **dominates** `0.50` with nothing traded away: the same recall, 25 correct marks out of 29 instead of 25 out of 32. The 62% / 87% this tier shipped with was read off 200 frames, where fifteen animals made each one worth 6.7 points of recall, and both figures moved by two dozen points on the larger sample — which is what a thin class does to a small one, and why `features.pet_candidate_threshold` is the standing lesson about values chosen in advance. Every box is stored with its score, so re-choosing this costs a query and no new pass over any image. |
| `features.landmarks_verify` | `false` | Whether to **check each landmark CLIP proposes with the local VLM** before the place is written: the model is asked what well-known place the frame shows, and only a proposal it names itself goes on. The order does not bend — CLIP proposes, the model checks, the corroboration behind `naming.landmark_threshold` decides; agreement between the two models never overrules a country named in the path. It exists because CLIP's failure here is not one of perception but of knowledge: the wrong cities scored 0.980 against 0.991 for the right one, and no threshold splits them. That is also why it was measured before it was built. On 104 frames with a known answer — 24 of them proposals CLIP believed and corroboration threw away — the model confirmed a wrong city zero times, at 92% accuracy; not because it knows every landmark but because it stays silent when it does not (71 of the 104 answers named nothing). Needs the `[vlm]` extra; if the weights will not load, the run behaves exactly as it does with this off, and with it off it is unchanged in every respect. |
| `features.landmark_candidate_threshold` | `0.5` | Who is shown to the model when `features.landmarks_verify` is on — the second, much lower threshold, exactly like the pair above. `naming.landmark_threshold` is high because nothing was checking CLIP's proposal; once something is, the selection widens. Measured on the 7 619 place-less frames of a live collection: `0.85` gives 10 proposals (8 kept by corroboration, 2 dropped), `0.7` — 66 (52 / 14), `0.5` — 151 (127 / 24). 151 questions is a couple of minutes of VLM. Never set above `naming.landmark_threshold` — the check is there to widen the band, not to narrow it, and a higher value is clamped back down. Ignored when the check is off. |
| `features.group_photo_faces` | `3` | How many detected faces make a photograph a **group photograph** — the second of the three face slices (§6). Not a confidence threshold: those slices are read straight off the `faces` table, so a frame is in one because the detector found a box on it. Three, because two people in a frame are a couple or a passer-by and the slice exists to find the gatherings. Raise it to keep only the crowds. |
| `features.portrait_face_share` | `0.08` | What makes a frame a **portrait**: exactly one detected face, covering at least this share of the frame area (the face box over width × height). Geometry, not confidence — a box over 8% of the area is about 28% of each side, i.e. head‑and‑shoulders rather than a person standing in a landscape. This is a starting value and **not a measurement on a real collection**; the boxes are stored, so re‑choosing it costs a query and no new pass over any image. A frame whose dimensions the index never learned is not in this slice — the share cannot be computed for it. |
| `features.sharpness_max_edge` | `512` | The size a preview is reduced to before sharpness is measured (the variance of a Laplacian). |
| `features.sharpness_band_min` | `30` | Below this a frame is plainly blurred and there is nothing to ask a model about. |
| `features.sharpness_band_max` | `300` | Above this it is plainly sharp. Between the two lies the band of uncertainty, and only that band reaches the VLM. |
| `features.subject_score_min` | `0.9` | The "there is a subject in this frame at all" threshold — what separates a shot from a pocket accident. |
| `features.blur_review_max` | `300.0` | How far the blur review list opens by default — the **depth of its first page**, not the edge of "blurred". The slice is an ordering: the softest frame first, "show more" continues down the same list, and where the frames stop looking blurred is read off the screen. Measured on 300 frames labelled "visibly smeared" (17 of them): a cutoff at 90 flags 7 frames and catches 2 (12% recall, 29% precision), at 300 it flags 47 and catches 9 (53%, 19%), at 700 it flags 120 and catches 14 (82%, 12%) — precision falls slowly, recall climbs quickly, which is exactly when a threshold is the wrong instrument. On a live collection of 19 211 photographs the first page is 523 frames at 90, 1 663 at 200, **2 968 at 300**, 4 988 at 450 and 7 859 at 700, so 300 is where half the blurred frames sit on a page of ~15% of the collection. **Not a verdict at any value**: four of five frames there are not blurred, and **nothing is ever deleted by this number.** |
| `features.low_resolution_mp` | `1.0` | The ceiling of the **Low resolution** slice of the Review workspace (§22), in megapixels: a photograph whose `width × height` is below this many million pixels is in it. The one number in this section that **measures nothing** — the two columns are written down when the file is indexed, so this is a window you choose rather than a threshold anybody calibrated. Measured on 22 095 photographs: 94 frames under 0.2 MP, 133 between 0.2 and 0.5, 479 between 0.5 and 1, and 17 493 above 12 — `1.0` selects 706, of which 682 are formally sharp and therefore invisible in every other slice. **Not a verdict** (a small frame can be the only surviving photograph), and videos are not counted. |
| `features.face_sharpness_max` | `200.0` | The same laplacian, measured **inside the face boxes** of a frame (column `frame_quality.face_sharpness`), and the number below which such a frame is a blur candidate. It exists because the whole-frame number answers "how much detail is in this picture", which is a different question from "is it in focus": a detailed sharp street and a smooth blurred face score alike, and on a hand-checked sample of 200 frames the whole-frame filter found 2 of the 33 blurred ones — 6%. Measured on the 68 frames of that sample that have a face (13 blurred): over the whole frame at 300 → 10 flagged, 2 right (15% recall); over the face crop at 100 → 17 flagged, 5 right (38%); at 200 → 33 flagged, 8 right (62%); at 400 → 44 flagged, 10 right (77%). So 200 quadruples recall for a comparable number of frames flagged. **Provisional**: 13 blurred frames means one frame is worth ~8 points of recall, so the direction was measured and the figure was not — `python scripts/measure_frame_quality.py --features sharpness` prints the sweep on your own collection. Two limits worth knowing: it covers only frames a face was found on (about a third of a typical archive — landscapes and objects have no such signal at all), and its precision is ~25% at every threshold above, i.e. three of four flagged frames are not blurred. **It ranks the blur list; nothing is deleted or reclassified by it.** |
| `features.eye_openness_max` | `0.18` | How open the eyes of the **largest face** on a frame are (column `frame_quality.eye_openness`) — the height of the eye opening over its width, measured off the 106-point face contour on the same preview everything else in this stage uses — and the number **below** which the frame joins the “Closed eyes” slice (§22). It is the one threshold here that a *smaller* value passes, because a closed eye is a thin slit. It replaced a question asked of a local VLM, and the table is why. Measured on the same 249 hand-labelled frames that question was judged on: the VLM → 60% precision at 9% recall (for ~92 minutes a run); eyelid geometry at `0.16` → 68% / 34%; at `0.18` → 62% / 48%; at `0.22` → 56% / 61%; a small classifier over the eye crop → 46% / 57%; CLIP over the same crop → 58% / 49%. Five times the recall of the model at slightly better precision, out of arithmetic over contour points rather than a network's opinion; the neighbouring rows are printed so the price of moving this is visible. The population is ~948 frames — 15.6% of everything with a face in it. Two limits worth knowing: it covers only frames a face was found on (run `sorta faces` first — without it the slice is empty and says so), and its precision is 62%, i.e. one frame in three of that list has its eyes open. **It ranks the list and opens it to a window “show more” continues past; nothing is deleted or reclassified by it.** |
| `features.store_embeddings` | `true` | Whether to keep the CLIP vector of every canonical photograph (table `clip_embeddings`) instead of discarding it once the junk stage has read its scores off it. Nothing is shown for it: it is what lets a later feature — search by words, an album from a query, "frames like this one" — work without a fresh CLIP pass over the whole collection. On by default, because the price is small (~60 MB per 20 000 photos, written inside a pass that runs anyway) and the off state is the one where each such feature costs a full pass. Turn it off on very large collections: 300 000 photos are ~920 MB. Vectors are stored L2-normalized in float32 together with the model that produced them — change `naming.clip.model` or `naming.clip.pretrained` and the stored rows are recomputed rather than used, because vectors of different models are not comparable. |
| `features.search_page` | `200` | How many frames a search by words takes at a time: `sorta search "cake"` prints this many, and `sorta album query "cake" --dest …` gathers this many. **Not a similarity threshold**, and there will not be one, for the same reason sharpness has none — a CLIP score orders frames against each other and means nothing in absolute terms, so "this really is a cake" is not a line anybody can draw. What this number chooses is the size of the sample a person then looks through: raise it to see further down the ranking, lower it for a shorter list — and in the web interface the list does not end there anyway: **Show more** loads the next page of the same ranking. Renamed from `features.search_limit`, which still works and still means this. Two limits of the method are worth knowing before you rely on it — compound queries ("a cake with candles on a table by the window") are weak while single subjects are what CLIP does well, and the population is personal photographs only (a screenshot or a document has no vector at all). Needs `features.search_index`. |
| `features.saved_slices` | `children` / `products` / `animals` | The **pinned slices** of the **Slices** tab: a name and the English phrases that slice is ranked by. A slice here is a **saved query**, not a filter with a threshold of its own — the vectors are the ones `features.search_index` already stores, and asking them costs one matrix multiplication (0.9 ms measured). Measured on 2026‑08‑02 on 200 hand‑labelled frames out of 22 096, the first time **recall** was measured and not just the precision of the top: children **61%** recall in the first portion and **89%** in a doubled one (there was no filter for them at all), products **65% / 95%** (the classifier's own `product` verdict found **0** of them), animals **60% / 87%** against **33%** for the `pets` label. That label stays and is shown beside the query slice: at 71% precision it answers "is this confidently an animal", which is a different question from "show me every animal", so the interface labels the two apart (**Animals** against **Animals · by query**). **People are not here** — the `faces` table answers that exactly and for free (§21) — and neither is **blurred**, where the sharpness filter is 100% precise on that sample against 36% for the query. **The phrases are English and should stay English**: they are not interface text, they go to a CLIP text tower, so `language:` does not touch them and the numbers above were produced by this wording. **How many phrases does not matter** — one, three and six differ by less than the noise of the sample — the list is there so a slice can be retuned, added or deleted **without code**. There is no membership threshold: the list is ranked, and **Show more** continues it `features.search_page` frames at a time. |
| `features.max_pinned_slices` | `12` | How many slices the **web interface** may pin into `features.saved_slices` above. **Not a resource bound** — a pin costs a line in the config file and one matrix multiplication when it is opened — but the same bound F133 applied to the screen when it removed thirteen controls from it: forty pins is a remote control again, and the slice you actually wanted becomes the hardest thing on the tab to find. Reaching it is **said out loud** («N slices are pinned — that is the limit»), never a pin that quietly does not appear. Editing `config.yaml` by hand is **not** governed by it: a longer list written there keeps every slice, and only the button stops adding more. |
| `features.search_index` | `false` | Whether to build the **search index**: a second CLIP vector per photograph (table `search_embeddings`), computed by a multilingual model and read by search alone. **Off by default because it is not free** — unlike `features.store_embeddings` it is a second CLIP pass over the collection, 19 753 frames in 635 seconds (~10.5 minutes) on the machine it was measured on, plus ~40 MB per 20 000 photographs. What it buys was measured on 217 hand-labelled judgements over 8 concepts: Russian queries go from 22% to 98% precision at top-5, and four of the eight (cake, food, mountains, children) go from returning **nothing at all** to working, while English does not regress (95% against 98%). With it off `sorta search` and `sorta album query "…"` have nothing to rank and say so — the classification vectors are deliberately not used instead, because a ranking produced by the wrong model looks exactly like a good one. |
| `features.search_model` | `xlm-roberta-base-ViT-B-32/laion5b_s13b_b90k` | The model of the search side, `<open_clip architecture>/<weights>`. A key of its own rather than `naming.clip.*`, and that separation is the whole feature: the landmark (0.85), animal (0.70) and cascade (0.50) thresholds are calibrated on the classification model's numbers, so search is not allowed to change it. Change this one and every stored search vector goes stale — the next run recomputes them, and vectors of two models are never mixed. |
| `features.restore_model` | `caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr` | The model behind **“Try to improve”** in the **Review** tab — the button that makes a model-processed **copy** of **one** frame you opened and chose. There is no on/off key for it because there is nothing to switch on: nothing is loaded until you press the button, and pressing it is the opt-in. The price is stated rather than hidden — ~400 MB of weights, downloaded from the network once (they need the `[vlm]` extra for `transformers`), and ~1 second per frame on the card this was measured on; offline with no cached weights the button says so instead of returning an empty result. `realworld` and not `classical`, which is the whole measurement: `swin2SR-classical` is trained on clean bicubic downscaling — a degradation a real archive does not contain — and lost to a plain unsharp mask, while `realworld-sr-x4` beat the mask outright. **Read this before using it: the model does not bring back what was lost, it draws something plausible.** That is why the result is always a new file marked as processed (`<name>_restored.jpg`, beside the original, never over an existing file), why the original is never touched, and why there is no way to run this over more than one frame at a time — no bulk button, no stage, no CLI command. The copy is indexed like any other file (it goes into the layout, the slices and albums), its link to the original is stored, and the pair is never shown as a duplicate to sort out. |
| `features.search_fusion` | `off` | Whether one query is answered by **both indexes at once** — the search index above and the classification vectors kept by `features.store_embeddings` — and how the two lists are put together. `off` ranks the search index alone, exactly as before, and does not read the other table at all. `rank` merges **by position** (reciprocal rank fusion): a frame both models rank highly beats a frame only one of them liked. `union` merges the two lists **as sets**: every frame keeps its best position, so a frame only one model found is not pushed out. The scores themselves are never added up in either mode, and cannot be — a cosine of ViT-L-14 and a cosine of the multilingual model are numbers of two different spaces that look comparable and are not. The price is one extra matmul over a stored table (~1 ms of query time) and no pass over any image; it needs `features.search_index`, because without a second index there is nothing to merge. **Off by default because the number that would choose otherwise does not exist yet**: the two models measure the same at the top (88/96/98% at ranks 1/3/5) while returning different frames, so what a merge is expected to raise is recall — and recall has never been measured for either of them. Measure it on your own labelled sample first: `python scripts/measure_search.py --fusion --queries-file queries.txt --labels marks.json` prints precision and recall at every depth for all four variants. |
| `features.restore_max_edge` | `1024` | The longer side a frame is scaled to **before** that model, and the single number that decides what you get back. A frame **below** it goes to the model untouched — 800 px in, 3200 px out, nothing given up, and that is the case the button was built for (a scan, a downloaded picture, an old small shot). A frame **above** it is **refused**: it would have to be reduced first and the ×4 would bring it back to about its own size (`4032 → 1024 → 4096`), the real detail of the original never reaching the model — and on blind pairs that came back indistinguishable from the original, so the copy would cost a run of the model and a near-duplicate file to buy nothing. The refusal names this limit, the size of the frame and this key, because the threshold is yours to move. The limit exists because the model works at the **upscaled** resolution: a full 4000 px frame would be 16 000 px wide inside it, around 780 megapixels, which does not fit on 32 GB. Raising it costs memory as the **square** of the number. Before you move it, run `python scripts/measure_restore.py`: it prints time, weight and peak memory per frame population (< 1024 px, 1024–2500 px, > 2500 px), always against the original as the baseline, and lays out blind pairs of “original / processed” — the only honest judge of whether the copy is better is a person looking at it, and “sharper” is not “better”. |

### The `vlm:` section

Everything that describes the **runtime of the local model itself** lives in the
`vlm:` section, and both of its consumers use it: the deep junk classification tier
(§14) and the `naming.provider: vlm` event namer (§12). The weights are the same, one
copy per process, so the settings are shared.

| Key | What it does |
|---|---|
| `vlm.enabled` | **The master switch for the model, and nothing else.** Default `false`. It permits the VLM to be loaded; by itself it runs nothing and costs nothing — every question the model is asked has a key of its own (`vlm.products`, `features.pets_verify`, `features.landmarks_verify`, `features.junk_rescue`), and this one decides whether there is anybody to ask. For a single run the same is done by `--deep`/`--no-deep` and by the "Deep analysis (VLM)" checkbox in the web UI. Without the `vlm` extra a run falls back gracefully to the fast CLIP tier. |
| `vlm.products` | **Product recognition** — the deep classification tier, named after what it gives you. Default `true`, the only subordinate key with that default: before this key existed the deep tier was what `vlm.enabled` did by itself, and a config written earlier has to keep working. This tier is the only producer of the `product` class — without it the layout has no `_Products` folder and the products slice is empty (not thin: empty) — and it is also what *corrects* a wrong `document` verdict. Subordinate to `vlm.enabled`: with the master clear nothing is loaded. The price is a pass over the frames the fast tier is unsure about: ≈ 95 minutes on the live 24,196-photo collection, or the band above the threshold of `features.junk_rescue` when that is on (955 frames, ≈ 12 minutes). |
| `vlm.model` | The model id. Default `Qwen/Qwen2.5-VL-3B-Instruct`. |
| `vlm.workers` | Threads preparing frames (decode + preprocessing) while the GPU classifies the previous one. Default `min(4, cores)`. It does not affect verdicts — labels are applied in candidate order whatever it is set to. |
| `vlm.max_edge` | The long edge the frame is scaled to before the model sees it — the main lever on what the tier costs. Default `896`. Lowering it is not free: documents are recognised by small text. |
| `vlm.exclude_classes` | **Privacy:** classes no VLM is ever shown. The default is `[document]` — that bucket holds passports, medical forms and bank papers, and the project already refuses to DECODE them for display. The model is local and nothing leaves the machine, but the call is yours. **The cost is real:** the deep tier is what *corrects* a wrong `document` verdict (a beach photo scored 0.95 as a document on a live run), so an excluded class keeps whatever the fast tier decided. Accepted: `document`, `product`, `screenshot`, `meme`; `[]` shows everything. `photo` cannot be excluded. |

> **An old config needs no editing.** The previous addresses
> `naming.vlm_enabled`, `naming.classify_vlm_model` and `naming.vlm_workers` are
> **still read** and work as aliases for `vlm.enabled` / `vlm.model` / `vlm.workers`.
> A key given in both places is taken from `vlm:`; a key given only at the old address
> makes Sorta log one warning per run saying that `naming.<key>` is deprecated and
> should be renamed. It is a warning, not an error — nothing broke, and you can rename
> it whenever it suits you. `vlm.max_edge` has no old address: it used to be a
> constant in the code.

### The `detect:` section

Everything that describes the **runtime of the object detector** lives in the `detect:`
section — a second kind of model, so a section of its own next to `vlm:`. Its one
consumer is the animal cascade (`features.detector`, §24).

| Key | What it does |
|---|---|
| `detect.enabled` | **The master switch of the detector**, default `false`. `features.detector` says what a detector is wanted for; this says whether one may be loaded at all — the same hierarchy `vlm.enabled` has over the VLM questions, and deliberately a separate switch: a detector costs 83.8 ms per frame and a few hundred megabytes, a VLM 0.78 s and 20 GB, so wanting one says nothing about wanting the other. No new dependency — torchvision is installed with the CLIP side already, and only the COCO weights are downloaded: once, by torchvision itself, into the torch hub cache (`TORCH_HOME`), which is a different cache from the Hugging Face one §20 is about. |
| `detect.model` | The torchvision detection model, by the name of its builder function. Default `fasterrcnn_mobilenet_v3_large_fpn` — the checkpoint every number above was measured with, and the reason the cascade is affordable. A heavier one (`fasterrcnn_resnet50_fpn`) finds a little more and costs several times the 83.8 ms. Change it and the stored boxes go stale: the rows record which detector produced them, so the frames are examined again rather than trusted. |

### Throughput settings

Four knobs decide how fast the heavy stages run. All of them are optional — the
defaults are chosen to be safe on modest hardware, and `config.example.yaml` carries
the full commentary and the measurements behind them.

| Setting | What it does | When to touch it |
|---|---|---|
| `index.exif_workers` | Parallel `exiftool` sessions during `index`. exiftool is a separate process, so this scales almost linearly (measured 11.8 → 2.0 ms per file going from 1 to 8 sessions). Default: auto, `min(8, cores)`. | Raise on a many‑core machine if `stage=index` dominates your log. |
| `naming.ocr_workers` | Parallel OCR detectors in `junk`. Each worker holds its **own** model copy in VRAM, so the default is deliberately conservative: `min(4, cores)`. | Raise only with VRAM to spare; lower it if OCR is what runs you out of memory. |
| `naming.clip.batch_size` | CLIP forward batch on the GPU. The CLIP path is decode‑bound, so this barely moves the needle. Default: 16. | Rarely worth changing. |
| `naming.clip.decode_workers` | Decode threads feeding CLIP — the real lever for `junk`/`landmarks` speed. Default: auto, `min(cores, 16)`. | Raise if `stage=junk` / `stage=landmarks` dominate and the GPU is idle. |

---

## 21a. Skipping folders, and correcting the layout by hand

Two different problems, two different tools. Getting them the wrong way round is the
usual source of confusion, so the wording is deliberate:

- **"do not scan"** — the files never enter the index at all.
- **"do not lay out"** — the files are indexed, but stay where they are.

### Excluding source folders before the scan

A source folder can be excluded *before* the walk reaches it, which is the only option
that saves any work: an excluded subtree costs no `stat`, no hash and no later stage.
On a real 400 GB collection, excluding one `Movies` folder removed 847 files and
54 GB from every stage of the run.

In the web app the first tab shows the folder tree of the source. Every folder has three
states: ☐ process, ◐ don't sort, ☒ don't scan — clicking the mark cycles through them,
and a folder's state applies to its whole subtree. From the command line:

```bash
sorta index --exclude-dir Movies --exclude-dir Screenshots
```

Both write the same file — `excludes.yaml` next to the database, or wherever
`index.excludes_file` points — so a folder excluded in one place stays excluded in the
other. The file is **keyed by source root**, and within a root by what the exclusion
means:

```yaml
"D:/Photos":
  skip_scan:      # do not scan: the files never enter the index
    - Movies
    - DCIM3/Screenshots
  skip_layout:    # do not lay out: indexed, left where they are
    - foto/Greece
    - foto/France
"E:/Archive":
  skip_scan:
    - temp
```

A folder lands in exactly one section: marking one state clears the other. A file in the
old shape (a plain list under the root) is read as `skip_scan` — there is nothing to
rewrite.

Because of that, switching sources needs no decision about old exclusions: each root
carries its own set and coming back restores it. Note that files already indexed under
a newly excluded path are **removed from the index** on the next `index` run — "do not
scan" and "is in the index" cannot both be true. The move journal is never touched.

### Correcting individual files

Automatic rules cannot see what you see. In the web app any file (or a selection) can
be:

- **excluded from the layout** — it is not copied or moved, and does not appear in the
  plan at all;
- **reassigned** — sent to any folder of the current layout.

Both outrank every automatic rule: the duplicate decision, the junk verdict, geo. They
live in the index and are wiped by a from-scratch reindex, like face labels and event
names.

### Where a file came from

Each row shows the folder the file was taken from, with the full path in the tooltip.
This is usually the fastest way to judge a wrong guess: a Colosseum match is plainly
wrong once you can see the file lives under a folder named after a Karelian park.

---

## 21b. Files with no reliable date

A photo whose date could not be established does not go into the same bucket as a
downloaded picture. The split is by whether there is any trace of a camera at all
(make, model or GPS):

- a camera shot with a lost date — the "no date" folder;
- no camera trace whatsoever — the **downloaded** folder.

On the validation collection this line fell almost perfectly: of 1 059 undated files,
1 057 had no camera trace and were messenger cache with names like
`10083666931142353280.JPG`; exactly 2 were real shots. The folder is deliberately not
named as a verdict — forwarded pictures are often worth looking through.


---

## 22. The Review workspace

The **Review** tab (§6) is one workspace for everything that has to be looked at by eye
and partly deleted. Four slices, switched by the buttons at the top, and each button
carries the number of frames still undecided:

- **Duplicates** — three tiers of sameness with three different defaults: byte copies
  collapsed into a number, the same picture suggesting its largest file (★), similar
  frames suggesting nothing at all (§10).
- **Blurred** — frames in order, the softest first. It is an **order, not a verdict**:
  read from the top and stop where the frames stop looking blurred to you. The first page
  opens as far as `features.blur_review_max` (default `300`) and the button simply
  continues down the same list. Where a face was found the frames are ordered by the
  sharpness measured **inside the face** (`frame_quality.face_sharpness`, §21) and come
  first — over the whole frame this signal finds 15% of the blurred frames, inside the
  face 62%. The counter says how many frames are **shown**, never how many the collection
  has: a detailed sharp street and a smooth blurred face score alike, so the list is a
  reading order and nothing here is marked automatically.
- **Closed eyes** — frames where the people most likely have their eyes closed, most
  closed first. It is **geometry, not a model**: the eyelid contour of the largest face on
  the frame, measured on every run for free (`features.eye_openness_max`, default `0.18`,
  §21). On a hand-labelled sample the list is **right 62% of the time** — one frame in
  three here has its eyes open — so nothing is ever marked or deleted automatically, and
  the button continues past the threshold into the doubtful part. Measured only where the
  detector found a face, so without a `faces` run this slice is empty and says so.
- **Low resolution** — photographs of fewer than `features.low_resolution_mp` megapixels
  (default `1.0`), the smallest first, with the size printed on every card
  (`1280×960 (1.2 MP)`).

**Low resolution is the one slice here that measures nothing.** The width and the height
are written down when the file is indexed, so this list does not find frames that *look*
small — it enumerates the frames that *are* small, and there is no threshold anybody
calibrated and no accuracy to quote. On a collection of 22,095 photographs it holds 706
frames, and 682 of them are formally sharp: no other slice shows them at all, which is
why it is a slice of its own rather than a corner of "Blurred".

**Small is not faulty.** Such a frame can be the only surviving photograph of somebody,
sent through a messenger ten years ago, so the slice is named after the fact and nothing
in it is marked for deletion by default. Two limits worth knowing: megapixels say nothing
about a **large frame ruined by compression** (a 4000×3000 picture full of JPEG artefacts
is not here — that is a different signal), and **videos are not counted**, because their
resolution has its own meaning. This is also the slice **"Try to improve"** was really
built for: Swin2SR ×4 is a super-resolution model, and 640×480 becomes 2560×1920.

**The decision goes into one shared journal, one per file.** There are three buttons:
**Mark for deletion**, **Keep**, **Clear the mark**. Marking "delete" is a mark, not a
deletion: those files leave for the `_delete` folder on the next layout (§9), and until
then nothing happens. A **Keep survives a recompute** — a frame you have decided about
is not asked about a second time, even if the next run scores it as blurred again. The
journal is shared by every slice, so a file that turns up both in "blurred" and in
"closed eyes" has one decision, not two.

**A third action: "Try to improve"** (`features.restore_model`, §21). Select **exactly
one** frame and press it: a model makes a **processed copy** and it appears as a **second
card beside the original**, marked as processed, with the same actions on it — so you
compare two pictures rather than read a message saying a file was saved. Keep either,
both or neither; choosing the copy does not mark the original for deletion, because those
are two decisions and the second one is yours.
**The model does not bring back what was lost — it draws something plausible**, which for
an archive is more dangerous than the blur: a smeared frame is honestly smeared, a redrawn
face looks real and is not. So the original is never touched, the copy says what it is in
its name (`<name>_restored.jpg`, beside the original, never over an existing file) and on
its card, and there is no way to run this over more than one frame — no bulk button, no
stage, no CLI command. The first press downloads ~400 MB of weights (they need the `[vlm]`
extra); after that it is about a second per frame, and while it works the button says so.
Offline and without cached weights it tells you that instead of returning an empty result.
Press it twice on the same frame and you get the copy you already have, not a second one.
The copy is an ordinary member of the collection — it is indexed, it goes into the layout,
the slices and albums, it carries the capture date of its source, and the pair is never
shown to you as a duplicate to sort out.
**On a full-sized frame the action refuses.** The model is ×4 and cannot be shown a whole
12‑megapixel shot: such a frame would be scaled to `features.restore_max_edge` (§21) first
and come back at about its own size — rebuilt from a reduced copy of itself rather than
sharpened from the original — and on blind pairs above that limit the measurement found no
gain at all. So the button is not offered there, a request made past it is refused as well,
and the answer names the limit, the size of this frame and the key that moves the limit:
the threshold is yours to change. Nothing is written for such a frame. On a frame under the
limit nothing is given up and nothing is said. Copies made before this became a refusal
stay where they are — removing them is your decision, not something a fix does for you.

**There is no "delete everything below the threshold" button, and there will not be
one.** That follows from a measurement rather than from caution. On 300 frames labelled
by the strict criterion ("visibly smeared", not "a little soft"; 17 of them blurred), a
cutoff at 90 catches 2 of the 17 and one at 700 catches 14, while precision drifts from
29% down to 12% on the way: **precision falls slowly, recall climbs quickly**, and the
line that separates a write‑off from a soft but wanted frame simply does not exist. So the
slice is a **list in order** and `features.blur_review_max` (§21) is only how far its
first page reaches — **nothing is ever deleted by that number**. Read the same signal as
an ordering and the top 10% of the list holds 41% of the blurred frames, the top 20% 53%,
the top 30% 65%: reading from the top and stopping where the resemblance ends beats any
number this program could pick for you.

While the Review holds undecided frames, the Layout tab shows a warning — see §6 for why
the order is what it is.

---

## 23. Search by words

The search goes by the image, not by file names and not by tags: every personal
photograph has a CLIP vector (`features.store_embeddings`, §21), and the query is
compared against it.

```bash
sorta search "cake"                 # the ranking: rank, closeness, path
sorta search "cake" --limit 50      # how many lines to print
sorta album query "cake" --dest /path/to/albums --apply   # the same thing, as a folder
```

In the web UI this is the search line at the top of the **Slices** tab (§6): type the
words, press **Search**, then gather what came back into a folder with the album button —
like any other slice.

**A person's name in the search line finds the person.** If you have named a face cluster
(§9), typing that name is not a question about words at all — it is an exact selection:
every frame of that person and nothing else, the merged clusters included (naming and
merging is exactly what makes that possible). The answer says which kind it is — "Frames
of a person: Irina — showing 200 of 214" instead of "Query …, closest first" — and the
cards carry no closeness number, because there is no order here to explain: a frame is
either in that person's cluster or it is not. There is no threshold, no depth and no trade
under **Show more**; the list is complete and merely shown in portions. It is the same
selection `sorta album person "Irina"` gathers — one rule, not two.

```bash
sorta search "Irina"                # the frames of a person: a list, no closeness column
sorta search --words "Rose"         # the ranking for the same string, when it is a word too
```

A name can be an ordinary word as well ("Rose", "Mark"), so **the second answer never
disappears**: the person comes first, and one click — or `--words` in the terminal — asks
for the ranking of the very same string. Matching is exact apart from case and stray
blanks ("irina " and "Irina" are one name); "Ira" does **not** find "Irina", because a
near miss on a name puts somebody else's photographs under it. A string that names nobody
is an ordinary query, and an unnamed cluster is found by nothing — there is no name to
type. Nothing is indexed for this and no model is loaded: it works on a collection whose
search index is empty.

**Pin it and the person becomes a tab.** The **Pin as a slice** button works on a name
exactly as it works on a query (see below), and the pinned slice answers the same set —
captioned as a person, not as an estimate, and gathering the person's album.

**It is a ranking, not a filter.** The list is sorted by closeness to the query and there
is no "this really is it" threshold, nor will there be one: the CLIP score orders frames
against each other and means nothing in absolute terms. Read top‑down and stop where the
resemblance runs out. `features.search_page` (default `200`) is the size of a PAGE, not a
similarity threshold and not a ceiling: **Show more** continues the same ranking further
down, without reordering it and without repeating a frame. Depth is worth the press — on
a hand-checked collection, doubling the list took the query for children from 61% to 89%
completeness — and it is a trade: the frames that arrive with the second page are the ones
the model was least sure about. The counter above says how many frames the ranking holds
in total, not how many are on screen.

**Pinned slices: children, products, animals by query.** Some queries are worth keeping,
so the **Slices** tab pins three of them beside people and events — you do not have to know
that a query is what is under them. They are **estimates and are labelled as such**: the
list is ranked, no model has checked it, and a pin says `· by query` so it is never mistaken
for an exact slice (**Animals · by query** stands next to **Animals**, which is the `pets`
label — 71% precision, verified by a model — and the two answer different questions). The
panel prints the phrases the slice asked, and they live in `features.saved_slices` (§21):
edit a phrase, add a slice, delete one — no code, no release. **Show more** is the main
button here: on the sample this was measured on, doubling the list took children from 61% to
89% completeness.

**Pin a query of your own.** The three above are a starting point, not the answer: on a
random sample of 200 frames a third of them fell into no class at all, and the ten
candidate slices for those 65 frames covered 26%, 23%, 22%, 20%, 18%, 17%, 15%, 12%, 12%
and 6% of them — not one reached a third of a third, and food, which everybody expected to
be large, came out at 8 frames. There is no such thing as *the* set of facets: for one
person they are mountains and children, for another receipts and cars. So the product does
not guess. Search for something, and when there are results the **Pin as a slice** button
appears beside the line: it asks for a name (the query itself is offered) and the query
becomes a pin like any other — the same grid, the same **Collect into folder** with link /
copy / move, the same **Show more**. Four things worth knowing:

* the pins are stored in `config.yaml` (`features.saved_slices`), **not** in the index, so
  they survive `sorta reset` and every re-processing;
* **Unpin the slice** sits inside the slice and asks first. It removes the pin and **not
  one photograph**;
* the arrows on the panel move a pin up and down the row; the order is the file's order;
* there are at most `features.max_pinned_slices` of them (12), and reaching that is said
  out loud rather than being a button that does nothing.

**A pinned query is an estimate, exactly like the three above**: about 60% of what you are
after in the first portion, about 90% in a doubled one, and precision falls as depth grows
— somebody who pins «mountains» will get hills and clouds too. And **the wording goes to
the model as it stands**: the search index is English until the multilingual one is built
for your collection, so a Russian or Japanese pin will work noticeably worse — the
interface says so at the moment you pin it, not a week later.

**Slices that are not queries do not unpin, and are never hidden by hand.** People,
events, animals and duplicates are the core of the product, and there is already one
control for them: the checkboxes on the run screen. Do not need animals — do not compute
animals, and the slice is not there. A second way to take the same thing off the screen
would inevitably disagree with the first, and you would be left guessing whether a slice
is missing because you hid it or because you never computed it. What such a slice **does**
owe you is an explanation of its own emptiness, and it gives one: **"this was not
computed"** with a link to the run screen when the stage has not run, and **"computed, none
found"** when it has. A bare zero reads as the second when it is nearly always the first.

**Four states of the search index.** The line under the input always says which one it
is in:

1. **The index is empty** — there is nothing to search yet. An ordinary run over the
   collection fixes it: no separate model and no extra setting are needed, the vectors
   are written on the same pass that classifies the frames anyway.
2. **The index was computed by another model** — its vectors are not comparable with the
   current one, so the ranking would be plausible nonsense. Those rows never enter the
   ranking; the collection has to be processed again, which recomputes them.
3. **Part of the collection is covered** — "searching N of M photographs": the rest join
   the index on the next run. That is the normal life of a growing archive, and telling
   "it is not in the collection" from "it is not in the index yet" matters more than a
   tidy number.
4. **Everything is ready** — "searching all M photographs of the collection".

**A limit measured on 2026‑08‑02: ask in English.** The index is computed by the
`ViT-L-14` model (`naming.clip_model`, `ViT-L-14-quickgelu` by default), trained on
English captions, so **queries in other languages work noticeably worse than English
ones**. Checked on eight pairs of queries: `cake` finds cakes, its Russian translation
does not. Until a multilingual index exists, the advice is blunt: phrase the query in
English even when the rest of your work is in another language.

Two more things worth knowing in advance: CLIP is weak on compound queries ("a cake with
candles on a table by the window") and good at single subjects; and the population is
personal photographs only — a screenshot or a document has no vector at all, so a
passport can never surface in the results.

---

## 24. Animals and frame quality

The signals about the frame itself, rather than about the place or the people in it. All
of it is **off by default** — this is the tier you pay for in time — and it is switched
on either by a flag for one run (§8) or by a key in `config.yaml` (§21).

### Animals

- **There is exactly one class, `animal`.** There is no species and there will not be
  one: the measurement says the binary question "is there an animal in this frame" is
  answered correctly in 92% of cases, and the species question is not. Hence one
  **Animals** slice in the UI, and one album in the terminal:
  `sorta album animal --dest …`, with no selector (§13).
- **CLIP answers it, not the VLM** — on a pass that runs anyway. That is why `--pets`
  costs minutes: the same coverage through the model would cost 4.3 hours.
- **The threshold `features.pet_threshold` is `0.70`.** Measured on 320 hand‑labelled
  frames: at `0.70` it marks 805 frames with a precision of 92% and a recall of 54%.
- **The verifying cascade** is switched on by `features.pets_verify`: CLIP proposes
  widely, the local VLM confirms or drops (it can tell a cat from a plush cat, CLIP
  cannot). Candidates are then selected by a separate, far lower threshold,
  `features.pet_candidate_threshold` — **`0.30`**. Measured on 500 random hand‑labelled
  frames: at `0.30` the cascade marks 28 frames at 82% precision and 64% recall, against
  20 at 90% and 50% for `0.50` and 18 at 94% and 47% for the bare threshold with no
  cascade at all. The wide gate buys recall with precision on purpose — expect about one
  wrong mark in five — and costs roughly 19 minutes against 12 on a collection of 20
  thousand photographs.
- **The object detector, when it is on, changes what this slice is.** With
  `features.detector` and `detect.enabled` on, a detection outranks the CLIP score in both
  directions — an animal found where the score was too low is in the slice, a frame CLIP
  called an animal with nothing detected on it leaves it — and the tab, the counter and
  the album all move together, without a run, the moment either switch is flipped. The
  trade is real and goes both ways: **62% precision at 87% recall** against the cascade's
  **82% at 64%**, which is roughly a quarter more animals found and a fifth of the
  confidence given up for them. The caption of the tab states both numbers. The F130
  answer still outranks the detector where there is one (a box detector calls a drawn cat
  a cat), and a frame the detector never examined keeps the verdict it had.
- **A false mark can be taken off by hand.** The card offers **Not an animal** / **This
  is an animal** / **Back to automatic**. The correction is stored in the index and
  **survives any recompute**: the next run will not put back a mark you removed. The
  tab, the counter and the `animal` album all read the same rule, so they cannot
  disagree with each other.

### Frame quality

Every signal here is computed with no model at all. Sharpness is the variance of a
Laplacian over the preview the stage has already decoded; the face number is the same
Laplacian inside the sharpest face box; and "are the eyes open" is the height of the eye
opening over its width, measured on the eyelid points of the largest face.

That last one used to be a question to the local VLM, and it was the expensive part of
this section — about 0.78 s per frame, hours of GPU over a collection. It is not asked any
more. On 249 labelled frames the model was right 60% of the time and found 9% of the
closed eyes; the eyelid geometry that replaced it is right 62% of the time and finds 48%,
for no model call at all. The two keys that switched the question on and chose who it was
put to are gone with it, and a `config.yaml` that still names them simply loads without
them.

The results show up in the Review (§22), and animals are the one thing here that still has
a per-run flag: `--pets`/`--no-pets` on `sorta run` and `sorta junk` (§8).

---

## 25. Troubleshooting

- **Before copying any command out of this list, check which of the three install forms
  you are on** (§3.1). `sorta doctor`'s `install profile:` line ends with it —
  `checkout`, `tool` or `installed` — and an installed copy has no `uv sync` to run.
- **`sorta doctor` says `torch: 2.13.0+cpu` on a GPU machine** — the extra never
  reached the install command. `uv tool install` has no `--extra` flag; the extra
  belongs inside the quoted spec: `uv tool install --force "C:\path\to\sorta[gpu]"`
  (§3.3). On an installed copy the same move is `sorta-setup --tiers gpu`, and
  `sorta-setup --restore-cpu` is the way back off it (§3.7).
- **`sorta doctor` shows no `CUDAExecutionProvider`** while torch reports CUDA — the
  plain `onnxruntime` (pulled in by `insightface`) overwrote `onnxruntime-gpu`, so
  face detection is on the CPU. Fix and explanation in §3.6.
- **Your code changes have no effect** — a non‑editable `uv tool install` is a
  snapshot of the code at install time. Reinstall with `-e` (§3.3) or use a project
  venv (§3.4).
- **`uv sync` (no extras) leaves `sorta faces`/`sorta junk` broken or inconsistent**
  — expected. Always install with an explicit profile: `uv sync --extra cpu --extra
  dev` or `uv sync --extra gpu --extra dev` (§2/§3). `cpu`/`gpu` are mutually
  exclusive; switching hardware later just means re‑running `uv sync` with the other
  one.
- **`No module named ruff` / dev tools missing** — add `--extra dev` to your `uv sync`
  (it's separate from the cpu/gpu profile, see above).
- **HEIC/RAW dates, previews, or video metadata missing** — install `exiftool` (see
  §3); it's required for those formats, Pillow only covers JPEG/PNG/TIFF/WEBP.
- **Faces/CLIP very slow on the GPU profile** — confirm the `gpu` profile actually
  landed (`uv sync --extra gpu` in a checkout, `sorta-setup --tiers gpu` on an installed
  copy) and that your driver supports CUDA 13; `sorta faces`/`sorta junk`
  print which onnxruntime execution provider they picked (`CUDAExecutionProvider` vs
  `CPUExecutionProvider`) near the start of their output.
- **Classification/faces slow even though you installed `--extra gpu`** — you're
  probably invoking `sorta` through bare `uv run sorta …`. `uv run` re‑syncs the
  environment to `pyproject.toml`'s base dependencies before each run, which drops
  the GPU torch build back to CPU unless you repeat `--extra gpu` on that exact
  command every time (see §3). Run the tool‑installed binary (`uv tool install
  ".[gpu]"`, then plain `sorta …`) or an activated venv instead — neither resyncs
  on every invocation. Verify the GPU is actually in use:
  `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.
  To change hardware profile, reinstall with the other extra — that's the same
  "change profile = reinstall with a different extra" step described in §3.
- **Deliberately forcing CPU on a GPU‑profile install** (e.g. to debug, or the GPU is
  busy with something else) — set `CUDA_VISIBLE_DEVICES=` (empty) for the command;
  both torch and onnxruntime respect it and fall back to CPU:
  ```bash
  CUDA_VISIBLE_DEVICES= sorta faces          # bash/Linux
  ```
  ```powershell
  $env:CUDA_VISIBLE_DEVICES=''; sorta faces  # PowerShell
  ```
- **`buffalo_l` re‑downloading every run** — the model cache
  (`~/.insightface/models/buffalo_l`) got deleted or isn't writable; make sure that
  path (or a symlink/junction to wherever you keep the model) persists across runs.
- **`database is locked`** — another Sorta process is writing (e.g. a pipeline run).
  Wait for it to finish; don't run two writers at once.
- **Free disk space dropped by gigabytes during a run** — most likely the preview
  cache (§18): ≈150 KB per photo and up. Check it with `sorta cache`, delete it with
  `sorta cache --clear`, move it elsewhere with `imaging.preview_dir`, or switch it
  off with `imaging.preview_cache: false` (at the cost of decoding every frame again
  in every stage).
- **A model refuses to download on a machine that already has other models** —
  expected: Sorta switches Hugging Face to offline mode once its cache is non‑empty
  (§20). Run the command once with `SORTA_ALLOW_MODEL_DOWNLOAD=1` to fetch the new
  weights.
- **A folder with non‑ASCII name (e.g. Cyrillic) seemed skipped by OCR** — fixed:
  images are decoded via an Unicode‑safe path; update to the latest version.
- **`sorta --help` is English even though the config says `language: ru`/`ja`** —
  expected, not a bug: the help texts live in typer decorators and are evaluated at
  import time, before the config is read. Everything else — progress lines, command
  summaries, folder names, the web UI — speaks the language from `language` (see §4).
  If messages come out in the right language but render as `????` in your terminal,
  that's a separate, purely cosmetic encoding issue (next bullet).
- **Cyrillic/Japanese text garbled in a Windows console** — cosmetic; the files and
  the web UI are unaffected. Use the web UI, a UTF‑8 terminal, or set
  `PYTHONUTF8=1` before running `sorta`.
- **`sorta landmarks` (or another command) fails with a relative‑path error like
  `data/landmarks.yaml` not found** — that path (`naming.landmarks_file` in
  `config.yaml`) is resolved relative to your **current directory**, not the repo.
  Either run `sorta` from the repo root, or set an absolute path for
  `naming.landmarks_file` in your `config.yaml`.

---

*Sorta keeps your originals safe and works locally. Review every plan before
`--apply`, and use `sorta undo` if anything looks wrong.*

## GeoStack

Use two sample photos from a walk, one with GPS and one without. You can use Sorta without [GeoStack Windows](https://github.com/shinKatana0/GeoStack).

1. Index the folder in Sorta. Filter by event if available and select both photos. Refresh the selection if it has changed.
2. Choose **Export selection to GeoStack → Windows · original references**. Choose **Create a separate collection**, name it Walk, set **Output ZIP file** to a new `GeoStack-collection.zip` and click **Export selected**.
3. In GeoStack Windows 0.5.6 choose **Open collection** and select the ZIP. Both photos belong to the collection. Only the geotagged photo has a map position. Check both with the GPS filters.
4. To update, select the existing collection in Sorta, choose a fresh output path and import the new revision. Reopening the same revision does not duplicate entries. A newer revision replaces the previous selection.

References require access to the original paths even offline. Moving the files or switching computers can break access. Exporting leaves originals unchanged. A reference ZIP can reveal local paths. Treat locations, names, people and events as private in every format.

For local Android testing only, **Portable · offline previews** suggests `GeoStack-portable.zip`. **Large portable collection (.gscollection)** suggests `GeoStack-portable.gscollection`. Transfer the export and import it under **Collections**. Previews work offline without the originals. Sorta can reuse cached previews on subsequent exports. Keep the originals and allow disk space for the cache.

| Export from Sorta | Windows | Android | Contents |
| --- | --- | --- | --- |
| Reference ZIP | Open | — | Local paths to originals |
| Portable ZIP | — | Import | Previews |
| `.gscollection` | — | Import | Streamed records and previews |

No export replaces a backup of the originals. Names, GPS coordinates, people and events can identify someone even without the original files. Share only with trusted recipients. Sorta can reuse cached previews. Leave space for the cache, export and imported copy. Streaming reduces the need to read the whole file at once, but device limits still apply.

## Doctor · GPU / CPU

**Which device should I use?** The CPU is sufficient for indexing and duplicate checks. GPU acceleration needs compatible drivers and packages. Set `SORTA_DEVICE` before launch. The default `auto` prefers GPU and reports a switch to CPU where supported. Choose `cpu` for CPU only or `gpu` to stop on a GPU failure. After a failure, close other GPU tasks and retry, or choose CPU for that run.

**How can I check?** Open Doctor in the installation you use. You can cancel the check. For CLI diagnostics run `sorta doctor --full --json`. A successful test covers the operation shown. A provider list alone cannot confirm execution. If both ONNX packages are present, validate a separate profile with one provider package. Preview the support report before sharing. Sorta does not upload it.

**Do I need Qwen?** Only for optional deep analysis with the `vlm` dependencies, compatible Transformers and separate weights. Allow several GB of storage. For cached Qwen2.5-VL-3B-Instruct weights, an isolated environment with `USE_HUB_KERNELS=NO` and `HF_HUB_OFFLINE=1` can run without fetching Hub kernels. Missing weights must be prepared separately.

### Upgrading and recovering files

Before upgrading from 0.7.0, close Sorta and back up originals, `%APPDATA%\sorta` and any external database. Check the unsigned installer against the published SHA-256. Keep Windows protections enabled. Use the same Windows account and installation folder. Verify your language, settings, collection and index before applying changes. Keep the backup for rollback.

Copy to an empty folder first. Move changes the original location. After cancellation or a crash, reopen the same index and check the move journal and both folders. Completed changes may remain. To reverse a batch, review it before using `sorta undo`. Undo can remove copies or links directly. It cannot restore deleted originals. If either file changed or ownership is uncertain, keep both files, compare their contents with your backup and resolve the conflict before retrying.
