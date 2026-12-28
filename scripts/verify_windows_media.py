"""Verify Windows media dependencies against approved wheels before packaging."""

from __future__ import annotations

import argparse
import hashlib
import re
import zipfile
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def check_wheel(lib: Path, wheel: Path, expected: str, package: str) -> None:
    if not re.fullmatch("[a-f0-9]{64}", expected) or digest(wheel) != expected:
        raise ValueError(f"Unapproved {package} wheel")
    module = "cv2" if package == "opencv_python_headless" else package
    lib = lib.resolve(strict=True)
    with zipfile.ZipFile(wheel) as archive:
        members = [entry for entry in archive.infolist() if not entry.is_dir()]
        allowed = {entry.filename.casefold() for entry in members}
        if len(allowed) != len(members) or f"{module}/__init__.py" not in allowed:
            raise ValueError(f"Ambiguous or incorrect {package} wheel")
        metadata = [name.split("/")[0] for name in allowed if name.endswith(".dist-info/record")]
        if len(metadata) != 1 or not metadata[0].startswith(package + "-"):
            raise ValueError(f"Invalid distribution for {package}")
        installed = [p.name.lower() for p in lib.glob(f"{package}-*.dist-info")]
        if installed != metadata:
            raise ValueError(f"Unexpected installed {package} version")
        for item in members:
            dest = (lib / item.filename).resolve(strict=True)
            if not dest.is_relative_to(lib) or dest.stat().st_size != item.file_size:
                raise ValueError(f"Invalid payload member for {package}")
            with archive.open(item) as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != digest(dest):
                    raise ValueError(f"Installed bytes differ for {package}")
        for folder in (lib / module, lib / (package + ".libs"), lib / metadata[0]):
            for path in folder.rglob("*"):
                if path.is_file() and path.relative_to(lib).as_posix().casefold() not in allowed:
                    raise ValueError(f"Unexpected file in {package}")


def check_payload(lib: Path) -> None:
    providers = [p.name for p in lib.glob("opencv*.dist-info")]
    if len(providers) != 1 or not providers[0].startswith("opencv_python_headless-"):
        raise ValueError("Expected exactly one headless OpenCV distribution")
    for path in lib.rglob("*.dll"):
        if path.name.lower().startswith("opencv_videoio_ffmpeg"):
            raise ValueError("Unapproved OpenCV FFmpeg plugin")
        if re.match(r"(lib)?x26[45]", path.name, re.I):
            raise ValueError("Unapproved external encoder in Windows payload")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument("--av", required=True, nargs=2, metavar=("WHEEL", "SHA256"))
    parser.add_argument("--heif", required=True, nargs=2, metavar=("WHEEL", "SHA256"))
    parser.add_argument("--opencv", required=True, nargs=2, metavar=("WHEEL", "SHA256"))
    args = parser.parse_args()
    for package, pair in (("av", args.av), ("pillow_heif", args.heif), ("opencv_python_headless", args.opencv)):
        check_wheel(args.lib, Path(pair[0]), pair[1], package)
    check_payload(args.lib)


if __name__ == "__main__":
    main()
