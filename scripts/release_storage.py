"""Local release scratch space. No production path is accepted as a cleanup target."""
import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import uuid
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".local" / "release-scratch"
MIB = 1024**2


def check(path):
    for part in (path, *path.parents):
        if os.path.lexists(part):
            s = part.lstat()
            if stat.S_ISLNK(s.st_mode) or getattr(s, "st_file_attributes", 0) & 1024:
                raise ValueError("Refusing a link or reparse point")


def preflight(mib):
    if mib < 1 or shutil.disk_usage(ROOT).free < (mib + 512) * MIB:
        raise ValueError("Insufficient free space for estimated peak plus 512 MiB reserve")


def digest(path):
    check(path)
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
        raise ValueError("Unexpected file type or hard link")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(MIB), b""):
            h.update(block)
    return [s.st_size, s.st_mtime_ns, h.hexdigest()]


def snapshot(folder):
    check(folder)
    rows = {}
    for f in folder.iterdir():
        if not re.fullmatch(r"[0-9a-f]{32}[.]part", f.name):
            raise ValueError("Unrecognized content")
        rows[f.name] = digest(f)
    return rows


def clean(run, apply=False):
    if not re.fullmatch("[0-9a-f]{32}", run):
        raise ValueError("Invalid run")
    folder = BASE / run
    receipt = BASE / (run + ".json")
    check(folder)
    check(receipt)
    if not folder.exists():
        return "ABSENT"
    if not receipt.is_file():
        return "ACTIVE"
    saved = json.loads(receipt.read_text("utf8"))
    if saved.get("run") != run or saved.get("status") != "PASS":
        return "PROTECTED"
    try:
        now = snapshot(folder)
    except ValueError:
        return "UNCERTAIN"
    if saved["files"] != now:
        return "UNCERTAIN"
    if apply:
        for name, record in now.items():
            target = folder / name
            if digest(target) != record:
                raise ValueError("Changed during cleanup")
            target.unlink()
        folder.rmdir()
    return "SAFE_GENERATED"


def verify_zip(source, limit, keep=False):
    # Stream members into a new private staging directory. Never trust entry paths.
    preflight(limit)
    check(BASE)
    run = uuid.uuid4().hex
    folder = BASE / run
    folder.mkdir(parents=True)
    remaining = limit * MIB
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        if len(entries) > 10000 or sum(i.file_size for i in entries) > remaining:
            raise ValueError("Extraction budget exceeded")
        for entry in entries:
            if entry.is_dir():
                continue
            with archive.open(entry) as src, (folder / (uuid.uuid4().hex + ".part")).open("xb") as dst:
                for block in iter(lambda: src.read(MIB), b""):
                    remaining -= len(block)
                    if remaining < 0:
                        raise ValueError("Extraction budget exceeded")
                    dst.write(block)
    record = {"run": run, "status": "PASS", "files": snapshot(folder)}
    with (BASE / (run + ".json")).open("x", encoding="utf8") as out:
        json.dump(record, out)
    return run, clean(run, not keep)


def inventory():
    for child in ROOT.iterdir():
        try:
            check(child)
            if not child.is_dir() or child.name == ".git":
                continue
            size = 0
            for base, dirs, files in os.walk(child):
                for sub in dirs.copy():
                    try:
                        check(Path(base) / sub)
                    except ValueError:
                        dirs.remove(sub)
                for name in files:
                    size += (Path(base) / name).lstat().st_size
            print(child.name, size, "logical bytes")
        except (ValueError, OSError):
            print(child.name, "UNCERTAIN")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inventory", "preflight", "verify-zip", "clean"])
    parser.add_argument("--peak-mib", type=int, default=0)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--run", default="")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--large-benchmark", action="store_true")
    args = parser.parse_args()
    if args.action == "inventory":
        inventory()
    elif args.action == "clean":
        print(clean(args.run, args.apply))
    elif args.action == "preflight":
        preflight(args.peak_mib)
    else:
        if args.peak_mib > 1024 and not args.large_benchmark:
            parser.error("Explicit --large-benchmark required above 1024 MiB")
        print(verify_zip(args.zip, args.peak_mib, args.keep))


if __name__ == "__main__":
    main()
