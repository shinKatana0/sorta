"""Build the Windows image-only OpenCV wheel from the locked unpacked distribution."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import zipfile
from pathlib import Path

META = "opencv_python_headless-5.0.0.93.dist-info"
RECORD = META + "/RECORD"
PLUGIN = "cv2/opencv_videoio_ffmpeg500_64.dll"
PLUGIN_HASH = "7aabff029d1fa47cf56ede4dbbe05dc62da3208f07cd16471d4c966a33f9aa31"
RECORD_HASH = "baf649607716bd984f6a1a7ea685734043313c043ec2ea4aac0bdec272bc0902"
OUTPUT = "opencv_python_headless-5.0.0.93-1sorta-cp37-abi3-win_amd64.whl"


def checksum(data: bytes) -> str:
    raw = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(raw).decode().rstrip("=")


def build(source: Path, output: Path) -> Path:
    """Keep the unmodified OpenCV extension and all notices. Omit one optional plugin."""
    source = source.resolve(strict=True)
    record = (source / RECORD).read_bytes()
    if hashlib.sha256(record).hexdigest() != RECORD_HASH:
        raise ValueError("Unexpected upstream OpenCV manifest")
    rows = list(csv.reader(io.StringIO(record.decode())))
    if len({n.casefold() for n, _, _ in rows}) != len(rows):
        raise ValueError("Duplicate wheel member")
    checked = {name for name, _, _ in rows}
    required = {PLUGIN, RECORD, "cv2/cv2.pyd", "cv2/LICENSE.txt", "cv2/LICENSE-3RD-PARTY.txt"}
    if not required <= checked:
        raise ValueError("Incomplete upstream manifest")
    manifest = io.StringIO()
    writer = csv.writer(manifest, lineterminator="\n")
    destination = output / OUTPUT
    with zipfile.ZipFile(destination, "x") as wheel:
        for name, expected, size in rows:
            if name == RECORD:
                continue
            file = (source / name).resolve(strict=True)
            if not file.is_relative_to(source) or file.stat().st_size != int(size):
                raise ValueError("Invalid upstream path or size")
            data = file.read_bytes()
            if checksum(data) != expected:
                raise ValueError(f"Content mismatch in {name}")
            if name == PLUGIN:
                if hashlib.sha256(data).hexdigest() != PLUGIN_HASH:
                    raise ValueError("The OpenCV plugin changed")
                continue
            if name == META + "/WHEEL":
                data = data.rstrip() + b"\nBuild: 1sorta\n\n"
            if name == META + "/METADATA":
                header, body = data.replace(b"\r\n", b"\n").split(b"\n\n", 1)
                data = header + b"\n\nSorta Windows build. The optional FFmpeg video plugin is omitted.\n\n" + body
            wheel.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_DEFLATED)
            writer.writerow((name, checksum(data), len(data)))
        writer.writerow((RECORD, "", ""))
        wheel.writestr(zipfile.ZipInfo(RECORD), manifest.getvalue().encode())
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(build(args.source, args.output).name)
