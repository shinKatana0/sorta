# [Sorta](README.md)

## Highlights

- **City / person / event sorting** from a single index — switching modes needs no
  re‑scan.
- **Offline geolocation** (bundled GeoNames) with GPS + session inference; optional
  online Nominatim/OSM.
- **Measured, on this machine, with everything switched on.** A first meeting with a
  collection of **38 493 files** (26 137 canonical) cost **4 h 35 min** — empty database,
  emptied preview cache, deep VLM tier included. Running it again over the same collection
  cost **4 min 16 s**.

  Read the second number precisely: that run had **four** new frames, so it is the price of
  *checking that nothing changed*, not of adding photographs. New frames cost what they
  always cost — the cheap tier, and about 0.7 s each in the deep one.

  Most of the first number is the deep tier, which is **off by default** and priced on the
  run screen before you start it. Without it the same collection is roughly an hour. The
  deep tier buys one thing the fast one cannot produce at all — the `product` class — and
  it is incremental, so its price is paid once.

  Hardware: RTX 5090 laptop GPU. On a weaker card, or on CPU, expect the deep tier to cost
  several times more; see *Running on a smaller card* below.
- **Faces and events are opt‑in** (`--faces`/`--events`, or the matching checkboxes) —
  they're the slowest stages and not everyone needs them.
- **Faces & people:** local detection + clustering (insightface), once enabled; name and
  merge clusters, then sort or build per‑person albums. **A name typed into the search box
  finds that person** — including clusters you merged — as an exact selection rather than
  a ranking.
- **Search your collection in words** (multilingual CLIP), and **pin any query as a tab**
  of its own. The built‑in slices are saved queries too, so a pinned one is not a lesser
  kind of thing.
- **Slices for what a photograph IS and what it turned out like:** people, children,
  animals, screenshots, memes, documents, products, downloaded images, blurred, closed
  eyes, low resolution.
- **Every slice states what it measured.** A caption saying "the model calls these
  on‑screen; about one in three is an ordinary photograph, check before deleting" is
  worth more than a number pretending to be a verdict. Lists are **ranked, not
  thresholded** — the product orders them and the person decides where to stop.
- **Duplicates:** exact (blake3) and near‑duplicate (perceptual hash) with a
  batch‑review UI.
- **Restore a soft frame** where it helps: measured on blind pairs, the model beats plain
  enlargement on **small** frames (62% against 10%) and does nothing measurable above the
  ceiling, so that is exactly where the action is offered.
- **Albums:** collect any slice or query into a named folder via **hardlinks** (near‑zero
  extra space), copy, or move — with a subset selection when you don't want all of it.
- **Local web app** (`sorta ui`), five tabs arranged by what they do to your files rather
  than by pipeline stage: **Overview** (the collection's condition on one screen),
  **Review** (duplicates, blur, closed eyes), **Layout** (where things go and by what),
  **Slices** (queries, pins and built‑ins), **Moves** (what the last batch did, and undo).
- **Trilingual** UI and folder names: **ru / en / ja**.
- Indexing works on CPU. Windows setup and optional models can download packages or weights. Photo analysis runs locally by default.
- **Safe by design:** dry‑run, journal + `undo`, blake3 verification, never overwrites
  (suffix `_1`, `_2`).

---

![The Overview tab — the condition of the collection on one screen, every number a link into the frames behind it](docs/assets/process.png)

![The Layout tab — the two things needed every time (where, and by what) on the desk; everything else behind the gear](docs/assets/layout.png)

### Two entry points, one job each

The **CLI runs the pipeline** — every stage, `sort`, `album`, `search`, and a per‑run flag
for every option. The **web app is where you decide**: resolving duplicates, correcting a
place, pinning a query, restoring a frame. `sorta dupes` lists duplicates; it does not
resolve them, because resolving them from a command line means choosing without seeing the
frames — and on blind pairs no rule we measured beat chance at that. Everything
reproducible is scriptable; nothing that needs an opinion pretends to be.

---

## System requirements

> [!WARNING]
> **Sorta is built for a machine with an NVIDIA GPU.** Every stage that costs real time —
> face detection, CLIP classification, the deep VLM tier — is a neural network, and the
> numbers below were measured on one.
>
> **The deep tier needs ~20.5 GB of VRAM** (a measured peak, not an estimate: Qwen2.5‑VL‑3B
> holds that much and a second copy does not fit). A 24 GB card runs it; a 8–12 GB card
> does not, and the run will fail rather than crawl. The rest of the pipeline is far
> lighter — about 3 GB — so **city sorting, duplicates, faces and events are comfortable on
> a 6–8 GB card**.
>
> **The CPU profile's base tier is measured; its model stages are not.** Index,
> geolocation, near‑duplicates and sorting by city cost **24 min 51 s** on 40 295 files
> (2026‑08‑22, 24 logical cores, cold preview cache). Nineteen of those minutes are the
> first decode of every frame into the preview cache — the GPU profile spends 19 min 02 s
> on exactly the same work, so it is not a penalty for having no card. What was **not**
> measured on CPU is everything that runs a model: classification, faces, landmarks, the
> deep tier. Those are the stages a GPU exists for, and we will not guess at them.


| | CPU profile (the `cpu` extra) | GPU profile (the `gpu` extra) |
|---|---|---|
| Hardware | Any x86‑64 machine | NVIDIA GPU + driver supporting **CUDA 13** |
| VRAM | n/a | **~3 GB** for everything except the deep tier (measured on RTX 5090: CLIP ViT‑L 2.0 GB + buffalo_l 0.6 GB) — **6 GB** comfortable. The **deep VLM tier peaks at 20.5 GB**, measured, so it wants a **24 GB** card |
| Speed | **Base tier measured 2026‑08‑22**, 40 295 files, 24 logical cores, cold cache: index 5 min 40 s · geo 3 s · phash 19 min 07 s · dupes 1 s — **24 min 51 s**. Model stages (classify / faces / landmarks / deep tier) **not measured on CPU** | Measured 2026‑08‑05, 38 485 files from cold: index 5.3 min · geo 3 s offline · landmarks 4.9 · classify 32.4 · faces 14.2 · events 2 s · junk 19.3 · phash 45 s — **77.5 min** in all, and ~10 minutes less with the preview cache warm. Read `phash 45 s` with its position: it runs fifth, when the earlier stages have already decoded every frame into the cache. First in line it costs 19 minutes, on either profile |
| Best for | City sorting + duplicates on any machine; smaller collections with faces/events on | Large collections with faces/events routinely on — the run above was **380 GB / 38 485 files** |

### Running on a smaller card

The 20.5 GB peak is the deep tier at its default input size. There are knobs, and here is
what each one is actually known to buy:

| knob | what it does | measured |
|---|---|---|
| `vlm.enabled: false` | the deep tier does not load at all | the rest of the pipeline needs ~3 GB — this is the real answer for a small card |
| `vlm.max_edge` | the frame size the model sees; tokens grow with area | 896 → 672 is **×1.48 faster**, and **7.5% of documents become "photo"** (300 frames, F102). The default stays 896 because that trade was judged bad; the knob is there for whoever judges otherwise |
| `vlm.workers` | threads preparing frames for the GPU | changes CPU-side preparation, not VRAM |
| `imaging.preview_cache_max_gb` | ceiling on the thumbnail cache | disk, not memory |

**Be plain about the shape of it**: nothing here turns 20.5 GB into 8. Lowering
`vlm.max_edge` reduces the peak because the token count falls with the area, but by how
much has not been measured — the resolution study priced speed and verdicts, not memory.
The honest advice for a card under 24 GB is to leave the deep tier off: it produces one
class (`product`) and nothing else in the product depends on it.

For command-line installations of either profile, use Python **3.11–3.14**, [`uv`](https://docs.astral.sh/uv/), and
**`exiftool` on PATH** (required for HEIC/RAW/video metadata — without it Sorta falls
back to Pillow, which only reads JPEG/PNG/TIFF/WEBP and no video). Disk space for the
index (SQLite) and thumbnails scales with collection size; `--copy` sorting needs
space for a second copy. By default `sorta album` creates hard links on the same volume.

Timings above are from our own hardware, not a guarantee. Full breakdown, including
RAM/VRAM notes, in the [user guide](docs/guide/user-guide.en.md#2-requirements).

### Why there is no Docker image

Sorta assumes an NVIDIA GPU. On a low-power home server a container would run the base
tier — index, geolocation, duplicates, sorting by city — and none of what makes this more
than a folder script: CLIP classification, face clusters, search by words. Handing the
least interesting half of the product to the machines least able to run the rest is a poor
trade, so there is no image, and that is a decision rather than an oversight.

The blocker is not packaging. The web app binds to `127.0.0.1` and has no authentication,
because on localhost it never needed any — and the screens it serves show faces, documents
and a delete button. Putting them on a network is a product question that wants an answer
before a Dockerfile, not after.

If you want an image, open an issue and say what hardware you would run it on. That is the
measurement this decision is missing.

---

## Quick start

### Windows: the installer (no `uv`, no terminal)

`sorta-<version>-setup.exe` on the [releases page](https://github.com/shinKatana0/sorta/releases/latest)
carries the **base tier** whole and works with no network afterwards: index, EXIF, geo,
duplicates and sorting by city — `exiftool` travels inside it, so HEIC/RAW/video dates and
GPS are read from the first run. Its shortcut opens the web app with an icon in the tray
and no console window. The heavier tiers — recognising what is in a frame (~1.6 GB), faces
(~400 MB), search by words (~1.4 GB), NVIDIA/CUDA 13 (~2.5 GB), the deep VLM tier (~7 GB) —
are offered once by the first‑run wizard (`sorta-setup`, re‑runnable at any time), and
**saying no to all of them leaves a working product**, not a stub. **Every tier you say yes
to is downloaded there and then**, on one progress line that redraws in place, instead of
arriving in the middle of the first run; refusing is still allowed and only changes when
it arrives. The first of them is what the layout runs on, so it is the one offered with
**yes** as the default answer. The NVIDIA row is offered **only when the machine has a
card and a driver new enough for CUDA 13** — it is the one tier that replaces the working
CPU profile rather than adding to it, and `sorta-setup --restore-cpu` puts that profile
back. Removing the program is an **Uninstall Sorta** item in the Start menu; its page asks
about your settings and about the downloaded models separately, and both answers default
to no.

**The Windows installer is unsigned.** Microsoft Defender SmartScreen may warn you or block installation. Compare its SHA-256 with the published checksum before opening it. Keep Windows protections enabled. Before upgrading, close Sorta and back up `%APPDATA%\sorta` and any custom database location. Keep settings and models when uninstalling if you intend to reuse them.

Everything below is the developer/CLI path — it is unchanged, and it is not what the
installer does.

```bash
# Install once — pick ONE of these. The extra goes INSIDE the package spec and
# selects your hardware profile (`cpu` and `gpu` are mutually exclusive).
uv tool install "C:\path\to\sorta[cpu]"       # no NVIDIA GPU — puts `sorta` on PATH
uv tool install "C:\path\to\sorta[gpu]"       # NVIDIA GPU + CUDA 13 driver
uv tool install "C:\path\to\sorta[gpu,vlm]"   # ...also the deep VLM tier
uv tool install -e "C:\path\to\sorta[gpu]"    # editable — for local code changes

sorta doctor                            # check what you actually installed (do this first)
cp config.example.yaml config.yaml      # set `sources` and `language`
# exiftool is required for HEIC/RAW/video — install it first (see Requirements)

# Easiest: the web app
sorta ui                                # http://127.0.0.1:8756 → Process a folder → review
sorta-tray                              # ...the same, with an icon in the tray (extra: tray)

# Or the CLI
sorta index /path/to/photos             # scan
sorta run                               # geo, junk + near-dup hashes (city+dupes)
sorta run --faces --events              # ...also detect faces and build events
sorta run --landmarks                   # ...also recognise places by sight (1.6 GB of weights)
sorta sort --by city --dest /path/to/sorted            # dry-run plan (CSV + HTML)
sorta sort --by city --dest /path/to/sorted --copy --apply   # apply (copy = non-destructive)
sorta undo                              # reverse the last batch if needed
```

`sorta-tray` (F207) is the same web app with an icon in the notification area — for a
Sorta started from a shortcut rather than from a terminal. Double-click the icon or pick
**Open** to open the window, **Quit** to close the program (it asks first if a run is
going). Add the `tray` extra for it (`…sorta[gpu,tray]`); without the extra, or on a
desktop that has no tray, it still serves — just with no icon.

**What a launch looks like** (F227): a small **"Sorta is starting"** window appears
*before* the program itself is imported, so the first seconds are never an empty screen;
the interface is handed over **as soon as the server can answer**, with the environment
and graphics‑card checks running behind the bind rather than in front of it; and a
**second click on the shortcut opens a tab in the copy that is already running** instead
of starting a second one — the port is the first question the launch asks, before anything
heavy is loaded.

> **`uv tool install` has no `--extra` flag** — the extra belongs in the quoted
> package spec, as above. Installed without it, you silently get the **CPU** profile
> (`torch==2.13.0+cpu`) on a GPU machine. `sorta doctor` is how you catch that: it
> prints the torch build, the onnxruntime providers, the geo database, and the log
> and preview‑cache paths.

Developing on the code instead? Use a project venv (`uv sync --extra gpu --extra
dev`, activate it, then run the same `sorta …` commands with live edits) — see
[Installation](docs/guide/user-guide.en.md#3-installation) in the user guide for
every install variant, `sorta doctor` output explained, the `onnxruntime`/
`onnxruntime-gpu` trap, and why a bare `uv run sorta …` isn't one of the paths.

Two things worth knowing before a big run: Sorta keeps a **preview cache** (one
decode per frame, ≈150 KB per photo — gigabytes on a large collection; inspect with
`sorta cache`, clear with `sorta cache --clear`) and writes a **run log** with
per‑stage timings to `%LOCALAPPDATA%\sorta\logs\sorta.log`
(`~/.cache/sorta/logs/sorta.log` elsewhere). Details in the user guide.

Full walkthrough (with real command output), command reference and config reference
are in the [user guide](docs/guide/user-guide.en.md).

---

## Safety & privacy

Sorta reads HEIC and HEIF photos and generates JPEG previews. It does not re-encode your originals as HEIC.

Face recognition is optional. If you select it during setup or run it for the first time, InsightFace may download the buffalo_l models (about 400 MB). The provider permits these weights for non-commercial research only. Without the models, you can still index photos, find duplicates and browse existing previews.

- **Sorting preserves file contents.** Sorting moves/copies files; EXIF is not rewritten.
- **Preview the plan first.** `sorta sort` starts with a dry run. Use `--apply` to carry out the plan. `sorta undo` uses the journal for the last batch of file operations. It cannot recover deleted originals.
- Recover files sent to the recycle bin there. Undoing copies or links can remove them directly.
- **Keep a backup regardless.** Everything above is design. A backup is what covers
  the case where the design is wrong.
- Online geocoding sends rounded GPS coordinates to Nominatim. With `naming.provider: local_vlm`, sample frames go to the Ollama server at `naming.vlm_base_url`. A remote address can send photos off your computer. [SECURITY.md](SECURITY.md)
- **Documents** (passports, receipts, medical papers…) are collected into a local
  `_Documents/` review folder and processed only on your machine.
- The web app binds to `127.0.0.1` only.

See [SECURITY.md](SECURITY.md) for details.

---

## Documentation

- **[User guide](docs/guide/user-guide.en.md)** — install, config, workflows,
  command & config reference, troubleshooting (EN / RU / JA)
- `docs/ARCHITECTURE.md` — architecture, module ownership, data contracts
- `CONTRIBUTING.md` — how to contribute · `SECURITY.md` — privacy & reporting ·
  `NOTICE` — third‑party attribution, and the licences of the model weights Sorta
  downloads (two of them non‑commercial research only)

---

## Development

```bash
uv sync --extra cpu --extra dev         # or --extra gpu
uv run python scripts/check.py          # gates: ruff + mypy + pytest (with coverage)
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full setup and quality-gate details.

## License

MIT — see [LICENSE](LICENSE). Bundled/queried third‑party geo data has its own
attribution requirements, and the model weights Sorta downloads at run time carry
their own licences — the face model and the deep tier's VLM are **non‑commercial
research only**. Both stages are opt‑in. See [NOTICE](NOTICE) §5.

## Release checks

Before pushing, review reachable history, authors, tags, files, media metadata,
dependencies, licenses and CI logs. Run Gitleaks in git and dir modes with full
redaction and review all findings. Test on synthetic data. Check signing, release
mode, nested payloads, notices and source correspondence. Record the reviewed
commit and hashes privately. Run `python scripts/test_verify_release.py`, then
`python scripts/verify_release.py ASSETS SHA256SUMS.txt` with an independent
manifest outside the folder. Stop on failure. Repeat on separate draft and public
downloads and verify the tag and CI result.

## Build storage

Inventory reports logical bytes. Estimate peak space from the expanded payload, build intermediates and compressed output. Allow another copy for download checks. The preflight reserves an additional 512 MiB. Only use the large benchmark flag for deliberate tests above 1024 MiB. ZIP checks stream to random scratch names and clean up on success. Use --keep for temporary staging. The clean command previews one completed run. Add --apply only after reviewing it. Changed files, active runs and rollback packages stay untouched.

```text
python scripts/release_storage.py inventory
python scripts/release_storage.py preflight --peak-mib 4096
python scripts/release_storage.py verify-zip --zip candidate.zip --peak-mib 768 --keep
python scripts/release_storage.py clean --run RUN_ID
python scripts/test_release_storage.py
```

`--large-benchmark` · `SAFE_GENERATED` · `ACTIVE` · `PROTECTED` · `UNCERTAIN`

## Doctor · GPU / CPU

**Which device should I use?** The CPU is sufficient for indexing and duplicate checks. GPU acceleration needs compatible drivers and packages. Set `SORTA_DEVICE` before launch. The default `auto` prefers GPU and reports a switch to CPU where supported. Choose `cpu` for CPU only or `gpu` to stop on a GPU failure. After a failure, close other GPU tasks and retry, or choose CPU for that run.

**How can I check?** Open Doctor in the installation you use. You can cancel the check. For CLI diagnostics run `sorta doctor --full --json`. A successful test covers the operation shown. A provider list alone cannot confirm execution. If both ONNX packages are present, validate a separate profile with one provider package. Preview the support report before sharing. Sorta does not upload it.

**Do I need Qwen?** Only for optional deep analysis with the `vlm` dependencies, compatible Transformers and separate weights. Allow several GB of storage. For cached Qwen2.5-VL-3B-Instruct weights, an isolated environment with `USE_HUB_KERNELS=NO` and `HF_HUB_OFFLINE=1` can run without fetching Hub kernels. Missing weights must be prepared separately.

[Device selection, diagnostics and recovery](docs/guide/user-guide.en.md#doctor--gpu--cpu)
