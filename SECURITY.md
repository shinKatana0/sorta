# Security & Privacy

Sorta processes personal photos and videos — including, potentially, images of
**identity and financial documents**. Privacy and data safety are core design goals.

## Data handling principles

- Sorta indexes files and runs built-in inference locally. The web interface listens on
  `127.0.0.1`. Anyone with access to the local session may see private content.
- Installing optional packages or running a model for the first time may contact
  package servers and model hosts. Allow space for downloads and cached weights.
  `HF_HUB_OFFLINE=1` restricts Hugging Face Hub access only.
- Offline geocoding uses bundled GeoNames data. If you select `geo.provider: online`,
  Nominatim receives rounded GPS coordinates.
- Event names use a template by default. With `naming.provider: local_vlm`, Sorta
  sends sample images to the Ollama endpoint in `naming.vlm_base_url`. It defaults
  to localhost. A remote address can send photographs off the machine.
- Doctor does not submit reports. Prefer the support JSON over raw console output
  or logs, which may contain local paths. Review anything you choose to share.
- Indexing and copying keep originals in place. Moving removes files from their
  original locations. Hard links share data. Undo can remove copies and links
  directly. Use the system recycle bin for items sent there and a backup for
  anything permanently deleted.
- GeoStack exports may contain paths, previews, names, locations and event data.
  Share them only with trusted recipients.

## Your responsibilities

- Back up original files, settings and the index before applying changes.
  Review the plan first. Stop other writers and preserve both copies if a
  transfer reports a conflict. Undo cannot recover deleted originals.

- The generated index (`sorta.db`) and any HTML plans/thumbnails contain metadata and
  derived thumbnails of your photos. Store them where you'd store the photos
  themselves, and exclude them from any accidental sharing.
- If you enable an online provider, review that provider's terms and privacy policy.
- Sorta does not encrypt your files or the index; use OS‑level protections as needed.

## Reporting a vulnerability

If you discover a security or privacy issue, please report it **privately** rather
than opening a public issue:

- Open a private security advisory on the repository (GitHub → *Security* →
  *Report a vulnerability*).

Please include steps to reproduce and the affected version/commit. We aim to
acknowledge reports promptly and coordinate a fix and disclosure.

## Scope

This project is a local tool with no server component beyond the opt‑in localhost web
app. There is no user account system, telemetry, or remote data storage in Sorta
itself.

Before publishing, use a clean checkout with Pillow and Gitleaks installed.
Run `python scripts/review_publication.py BASE VERSION LICENSES.json` with the
last public commit, proposed version and independently checked license hashes.
Keep identity terms in a private file outside the checkout (`--identity-file`).
Review each finding by line against localized resources, fixtures and upstream
attribution. Compare translations, commands, anchors and screenshots manually.
Scan the full proposed history and extracted packages with Gitleaks using
`--redact=100`. Check taggers, CI logs, native licenses and corresponding
sources. Run `python scripts/verify_release.py ASSETS MANIFEST` on the exact
upload set and again on fresh downloads. Keep reports private.
