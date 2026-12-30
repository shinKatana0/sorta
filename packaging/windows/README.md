# The Windows installer

`sorta-<version>-setup.exe` carries the **base tier** whole and offers the heavier ones
once, by name and by price. This directory holds the Inno Setup script; everything that
can be decided before a byte is downloaded lives in `scripts/build_installer.py` and is
checked by `tests/test_build_installer.py`.

## Building it

The examples below produce development builds. For redistribution, use the controlled media wheels listed in [media-wheels.json](media-wheels.json) and verify the staged files before compiling. The default dependency resolver alone does not establish release provenance. Keep the matching source bundles and notices with the installer.

The [hosted workflow](../../.github/workflows/installer.yml) uses a release draft targeting the exact reviewed main commit. The acquisition job checks the digest against `candidate.json` before transferring only the cleared installer as a one-day Actions artifact. This file is publicly accessible. Never dispatch for confidential inputs. The installation job has read-only access. No workflow publishes a release.

```powershell
# what the build needs on the machine: uv, Inno Setup 6 (ISCC.exe), and exiftool
python scripts/build_installer.py --dry-run          # print every step, run none
python scripts/build_installer.py --exiftool C:\tools\exiftool
python scripts/build_installer.py --no-exiftool      # the Pillow-fallback variant
```

The payload is a directory that is COPIED to wherever somebody installs the program:

```
python\      a standalone CPython, fetched by `uv python install`, and beside it the
             three MSVC runtime libraries torch and onnxruntime import; in its
             `Lib\site-packages\` the `.pth` that finds `lib\` and the `sitecustomize.py`
             that points TLS at the certificates in it
lib\         the packages, from `uv pip install --target` — a plain tree, not a venv
uv.exe       the same resolver, kept for the tiers the wizard offers later
exiftool\    the metadata reader and its `exiftool_files\`
favicon.ico, config.example.yaml, LICENSE, NOTICE
sorta-install.json   what was shipped, in paths relative to itself
```

`--target` and not a virtualenv, deliberately: a venv records the absolute path of the
interpreter it was created from, so it cannot be built here and installed there, while a
target tree records nothing at all and is found by one `.pth` file.

## Bundled ExifTool

When the installation manifest selects the bundled ExifTool, Doctor and metadata
processing look for that copy first. An independent CLI installation can resolve
a different executable. Run diagnostics in the installation you actually use.

Without it the metadata reader falls back to Pillow, which reads JPEG/PNG/TIFF/WEBP and
no video — an iPhone library then arrives with no dates and no GPS, which is precisely
the trimmed install the tiers exist to avoid. So the binary travels inside the payload
(~25 MB, free licence, attributed in `NOTICE` §3), together with its `exiftool_files\`
directory: the Windows build of exiftool is an executable **plus** that directory, and
the executable alone does not start.

Bundling a binary means owing an update to whoever installed it, and an obligation
nobody can see the state of is not one that gets met — so `exiftool -ver` is recorded in
`sorta-install.json` at build time. A build made on purpose without it (`--no-exiftool`)
is not a broken build: the manifest says so and the wizard then SAYS which formats will
not be read.

## The MSVC runtime travels in `python\`, and a watchdog says whether it does

The installer built before F218 could not load `torch` on a clean Windows 11. The first
install into a fresh virtual machine got:

```
WinError 126: the specified module could not be found.
Error loading ...\Sorta\lib\torch\lib\c10.dll or one of its dependencies
```

Reading the import table of all 439 modules of the payload named three libraries of the
Microsoft Visual C++ runtime:

```
msvcp140.dll                25 modules want it. It WAS in the payload — sklearn ships a
                            copy in lib\sklearn\.libs\ — but nothing looks there.
msvcp140_1.dll              onnxruntime wants it. Not in the payload at all.
msvcp140_atomic_wait.dll    torch_python wants it. Not in the payload at all.
```

The defect is wider than torch: `msvcp140_1.dll` is onnxruntime's, so faces and CLIP were
dead too. What survived was everything that imports neither — index, EXIF, geo,
duplicates, `doctor`. The installer shipped a product whose machine half was silently
gone, and nobody noticed because the Visual C++ Redistributable is on every development
machine, put there by a dozen unrelated programs.

**The fix is where the loader already looks.** `vcruntime140.dll` and `vcruntime140_1.dll`
were fine all along, because standalone CPython puts them in `payload\python\` — the
directory of the executable, which the Windows loader searches. So the three go there
too. That is app-local deployment of the runtime, which Microsoft supports explicitly.

**Not `vc_redist.x64.exe` run from the installer**, the way almost everybody does it: it
needs an administrator, and `PrivilegesRequired=lowest` is a promise this installer is
built around (F211), not a decoration to drop over a missing file.

**And not a copy out of the build machine's `System32`**, which would pin the release to
that machine's patch level and be unreproducible the moment somebody else builds. The
build downloads the official `vc_redist.x64.exe` from a permanent, versioned Microsoft
URL (`aka.ms/vs/17/release/...` is always the newest one and therefore not a pin),
verifies its SHA-256, reads the offset of the packages cabinet out of the bundle's
`.wixburn` section, and unpacks the three files with Windows' own `expand.exe`. Nothing
is executed, nothing needs administrator, and the version lands in `sorta-install.json`
beside exiftool's. The redistributable is cached in `dist\windows\cache\` — an offline
build machine can be given the file by hand, and the checksum is checked either way.
Attribution is in `NOTICE` §4.

### The watchdog: the payload carries what it imports

`build_installer.py` reads the import directory of every `*.dll` and `*.pyd` of the
staged payload and requires each imported name to be either **inside the payload** or
**provided by Windows**. It runs in the build — an incomplete payload never reaches Inno
Setup — and again in the test suite, so that an edit to the list of system libraries
cannot pass in silence.

This is deliberately a check about FILES rather than about starting the program, and that
is the whole lesson of this feature. The build machine has the runtime in System32, and so
does `windows-latest` — it is a developer image. "Does it run on the runner" answers
whether the RUNNER has the runtime, not whether the payload is complete, so the F216
workflow would have gone green on the broken payload too. Reading the files needs no
clean machine, no virtual machine and no runner, and it would have caught this before the
first install.

Two things it is worth knowing about the check:

- **The list of system libraries is the check.** Too soft and it passes on a broken
  payload; too strict and it goes red on every build until somebody switches it off. It
  is kept explicit in `SYSTEM_DLLS`, with one line per name saying why it is there, and
  the families `api-ms-win-*` and `ext-ms-win-*` are Windows API sets —
  `api-ms-win-crt-*` in particular is the universal C runtime, which is **part of Windows
  10 and 11** and is not something a payload should carry. `msvcp140.dll` is deliberately
  NOT on that list, and a test pins that: put it there and today's defect passes again.
- **"Carried" means the name is in the payload, anywhere.** numpy and shapely ship their
  own copies of the runtime under mangled names (`msvcp140-a4c2229b….dll`) that only
  their own package's directory makes findable, and a check insisting on one canonical
  location would go red on every build because of them. WHERE a library sits so the
  loader finds it is fixed by putting the runtime in `python\`; what the watchdog answers
  is the other half — whether the payload contains it at all. That half was unchecked.

The proof that it can go red is in `tests/test_payload_carries_what_it_imports.py`, which
assembles a payload with a module importing a name nothing carries and reads the
complaint back. We have shipped checks that pass no matter what before (F182, F216).

## The payload carries its own trust, not the machine's

The installer built before F221 could not download anything at all on a clean Windows.
The first run in a fresh virtual machine stopped at the verdicts stage:

```
stage failed: verdicts
Processing error: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED]
  certificate verify failed: unable to get local issuer certificate (_ssl.c:1032)>
```

The weights go through `urllib.request.urlopen`, and on Windows urllib verifies the chain
against the **system root certificate store**. On a freshly installed Windows that store
is nearly empty — Windows fetches roots on demand, and on a clean machine that regularly
does not happen. The stage that failed is the one that builds CLIP, but the defect is
wider than any stage: faces, search by words and the deep tier download the same way, so
**no tier could be added at all** and the whole tiered construction was unreachable on
the machine it was built for.

`certifi` was in the payload already — `requests` and `huggingface_hub` depend on it and
use it by default, which is why those two paths always worked. Plain `urllib` had simply
never heard of it. So the payload now points its own interpreter at that same set:

```
python\Lib\site-packages\sitecustomize.py   sets SSL_CERT_FILE and SSL_CERT_DIR to
                                            ..\..\..\lib\certifi\cacert.pem
```

Four things about that choice, because each of them is a way the fix could have been
narrower than the defect:

- **certifi and not `truststore`, and not filling the system store.** certifi's set is
  self-contained and versioned with the delivery, so it does not depend on the state of
  the machine at all — the same principle the missing MSVC runtime was fixed with.
  `truststore` does the opposite: it defers to the operating system's store, and the
  operating system's store is exactly what is empty here.
- **`sitecustomize` and not a shortcut, a launcher or an entry point.** There are five
  ways this program starts — the two Start-menu shortcuts, `sorta-setup`, the console
  command and the tray — and a variable set in one of them fixes one route out of five.
  CPython imports `sitecustomize` out of `site-packages` while it is still starting up,
  before a line of our code runs, on every one of the five. It also touches nothing
  outside the process: `os.environ` there is that interpreter's own, and nothing is
  written to the machine.
- **`setdefault` and not assignment.** A corporate proxy with a root of its own is an
  ordinary thing, and somebody who has already named their own set keeps it.
- **A path derived from `__file__`.** The payload is built here and copied to somebody
  else's disk — the same reason `lib\` is found by a relative `.pth`.

**Certificate verification is not weakened anywhere.** No `verify=False`, no
`ssl._create_unverified_context`, not even "just for the download": a program that
downloads and then RUNS model weights has to know where they came from. A test pins the
absence of every one of those names.

### The guard: an empty root store, not a working network

The defect lived because **checking whether TLS works on a machine where TLS works proves
nothing.** The build machine's root store is full, and `windows-latest` is a developer
image — both would have gone green on the broken payload, exactly the way they did for
the missing MSVC runtime.

So `tests/test_payload_carries_its_trust.py` does not check the network. It starts an
interpreter whose root store is **empty** (`ssl.enum_certificates` returning nothing is
precisely a clean machine's store), puts one known certificate in a payload-shaped
directory, and reads back what `ssl.create_default_context()` ends up trusting: with the
shipped `sitecustomize.py` on the path it is exactly that one certificate, and with it
taken away it is whatever the machine has. It also pins that a set the person configured
themselves survives, and that a payload moved to another directory points at its own copy.

**It has been seen going red**, which is the only reason to believe any of the above: with
the two `os.environ.setdefault` lines removed from `sitecustomize.py`, four of its tests
fail — `SSL_CERT_FILE` comes back unset and the context trusts something that is not the
payload's certificate. That is the same demonstration F182, F216 and F218 each ended up
needing.

Beside it, the build refuses to compile an installer whose payload is missing either half
of the pair (`payload_trust_gap`), and the workflow checks after installing that
`SSL_CERT_FILE` points inside the installation. **Neither of those is a test of TLS** —
the hosted runner already has a populated certificate store.

### Certificate bundle fallback for older installations

The workaround, for an installation that already has the defect:

```powershell
$env:SSL_CERT_FILE = "$env:LOCALAPPDATA\Programs\Sorta\lib\certifi\cacert.pem"
```

It is per-shell and therefore per-route, which is the whole reason it is a workaround and
not the fix.

## Windows installer acceptance

The unsigned installer may trigger SmartScreen. Check its SHA256 before use and keep Windows protections enabled.

Run the installer workflow on main after reviewing the source, licenses, static payload and transfer manifest. Publish only the file that passed. The manifest binds the installer bytes and the sorted installed files. Hash each UTF-8 relative path with forward slashes, a NUL byte, its lowercase SHA-256 and a newline, in Unicode code point order. Only Inno's generated uninstaller pair is outside that inventory.

The hosted test runs the silent current-user install outside the checkout. It checks the embedded runtime and native modules, CLI, loopback UI, synthetic media, selection export, GeoStack's packaged collection verifier and silent removal. It checks certificate bundle wiring, not an empty Windows trust store. No models are downloaded.

### Optional interactive checks

On a clean machine check the shortcut and tray, refuse every optional tier and inspect the initial configuration. The hosted run does not measure physical display behavior, interactive UAC or standard-user permissions.

## Uninstalling

Silent removal retains settings and caches. Interactive removal offers separate choices for models and local data. Model caches may be shared with other programs. Back up the profile and any separate database first.

## Windows media libraries

The Windows installer uses controlled wheels for PyAV and pillow-heif
and a separate image-only build of OpenCV. A standard dependency resolution
alone does not reproduce these binaries. Install the approved wheels in a
fresh staging tree. Never merge them over the recorded files of older builds.

Use the source archives accompanying the Windows binaries for the codec build
recipes. For the OpenCV image wheel, extract the locked 5.0.0.93 Windows x64
wheel to an empty folder and run
`python scripts/build_image_opencv.py unpacked output` with an empty output
directory. The script verifies the upstream RECORD and all original members.
It retains cv2.pyd and the license texts and omits the optional FFmpeg video
plugin. Sorta uses PyAV for videos. The native OpenCV extension is unchanged.

Before compiling with Inno Setup, verify the staged lib directory against the
three wheels and the approved hashes in media-wheels.json. Run the command
below from the repository root with local paths and hashes substituted.

```text
python scripts/verify_windows_media.py LIB --av AV_WHEEL AV_SHA256 --heif HEIF_WHEEL HEIF_SHA256 --opencv CV_WHEEL CV_SHA256
```

Recheck the extracted installer independently. A different wheel digest needs
a new review of the build inputs and the installed native libraries.

## Reproducing the 0.7.1 Windows runtime

Use the [Astral CPython build for Windows x64](https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.13.18%2B20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz)
with SHA-256 `8eeb270d51cc9cd544cb6c314719f170b251859b61016ec7915494d016ef5932`.
Stage the python directory without bytecode. Retain the Python license, pip notices,
the uv management marker and the build identifier 20261215. Apply the same three
MSVC libraries, sitecustomize.py and relative _sorta_lib.pth as in build_installer.py.
Confirm Python 3.13.18 and pip 26.3.1. Use the controlled multimedia wheels described
above and verify the inventory before invoking Inno Setup. The installer removes
only the obsolete package metadata and runtime files listed in its upgrade section.
