<img src="docs/assets/icon.png" alt="" width="72" align="left" hspace="12">

# Sorta

> Languages: **English** · [Русский](README.ru.md) · [日本語](README.ja.md)

Find duplicate shots from a trip, compare previews and plan folders by date or place. Start with one folder on your Windows PC. You can index photos and check duplicates offline on a CPU.

**[Download Sorta for Windows](https://github.com/shinKatana0/sorta/releases/latest)** · [User guide](docs/guide/user-guide.en.md) · [Requirements and command examples](REFERENCE.en.md)

1. Check the published SHA-256, then run the setup EXE. You can decline optional downloads.
2. Open **Sorta** from Start. In the local browser window, choose a folder and index it.
3. Review duplicates and preview a layout before applying changes. Try copying a few files to an empty folder first.

![Reviewing a sample collection in the local web app](docs/assets/hero.gif)

One earlier run covered 38,485 files (380 GB). For your library, allow space for the index, previews and any copies. Check preview storage with `sorta cache`.
Before upgrading to 0.7.1, back up your settings and photos. Undo may leave files from older journals in place when ownership cannot be verified. Compare the files before removing any copies.

## Files and privacy

Indexing leaves originals in place. Moving and deleting change your library. Hard links share file contents, so keep an independent backup. Online geocoding can send coordinates to a provider. An optional Ollama server receives sample photos. Keep it on localhost for local processing.

Optional downloads include image recognition (~1.6 GB), text search (~1.4 GB), faces (~400 MB, non-commercial research only) and GPU support (~2.5 GB). Only the optional deep model reached 20.5 GB of video memory in testing.

**The Windows installer is unsigned.** Microsoft Defender SmartScreen may warn you or block installation. Compare its SHA-256 with the published checksum before opening it. Keep Windows protections enabled. Before upgrading, close Sorta and back up `%APPDATA%\sorta` and any custom database location. Keep settings and models when uninstalling if you intend to reuse them.

## Map a selection

[Send selected photos to GeoStack](docs/guide/user-guide.en.md#geostack) with Sorta and [GeoStack Windows 0.5.6](https://github.com/shinKatana0/GeoStack). Both apps also work independently.

## Command line

The shortcut uses the bundled runtime. `sorta ui` uses the installation on your shell's PATH. Check it with `sorta doctor`. An editable install reads changes from its checkout. A regular install such as `uv tool install "C:\path\to\sorta[gpu]"` copies a snapshot. See the [setup guide](REFERENCE.en.md) before choosing a GPU profile.

[Device selection, diagnostics and recovery](docs/guide/user-guide.en.md#doctor--gpu--cpu)

[Security](SECURITY.md) · [License](LICENSE) · [Third-party notices](NOTICE) · [Changes](CHANGELOG.md)
