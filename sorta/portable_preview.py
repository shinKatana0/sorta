"""Bounded, metadata-free previews made directly from a verified source copy."""
from __future__ import annotations

import io
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageCms, ImageOps

from . import launch
from .imaging import _ensure_heif_registered, _extract_video_frame

QUALITIES = {"compact": (1024, 78), "balanced": (1920, 85), "high": (2048, 90)}
SOURCE_BYTES = 256 * 1024 * 1024
SOURCE_PIXELS = 64 * 1024 * 1024
_EMBEDDED_BYTES = 24 * 1024 * 1024


def _embedded_raw(path: Path, edge: int) -> bytes | None:
    from .exif import exiftool_binary

    tool = exiftool_binary()
    if not tool:
        return None
    orientation = launch.run(
        [tool, "-n", "-s3", "-IFD0:Orientation", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15, check=False,
    )
    if orientation.returncode or orientation.stdout.strip() not in (b"", b"1"):
        return None
    best, best_edge = None, min(edge, 1024) - 1
    for field in ("JpgFromRaw", "PreviewImage", "OtherImage"):
        with tempfile.TemporaryFile(dir=path.parent) as output:
            result = launch.run([tool, "-b", "-" + field, str(path)], stdout=output,
                                stderr=subprocess.DEVNULL, timeout=20, check=False)
            if not result.returncode and 0 < output.tell() <= _EMBEDDED_BYTES:
                output.seek(0)
                candidate = output.read()
                try:
                    with Image.open(io.BytesIO(candidate)) as image:
                        candidate_edge = max(image.size)
                except OSError:
                    continue
                if candidate_edge >= edge:
                    return candidate
                if candidate_edge > best_edge:
                    best, best_edge = candidate, candidate_edge
    return best


def _heif_container_transform(path: Path) -> bool | None:
    from .exif import exiftool_binary

    tool = exiftool_binary()
    if not tool:
        return None
    result = launch.run([tool, "-G1", "-j", "-n", "-QuickTime:Rotation", "-QuickTime:Mirror", str(path)],
                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15, check=False)
    if result.returncode:
        return None
    tags = json.loads(result.stdout)[0]
    return any(tag in tags for tag in ("QuickTime:Rotation", "QuickTime:Mirror"))


def _photo(path: Path, kind: str, edge: int) -> Image.Image | None:
    _ensure_heif_registered()
    raw = _embedded_raw(path, edge) if kind == "raw" else None
    if kind == "raw" and raw is None:
        return None
    with Image.open(io.BytesIO(raw) if raw is not None else path) as source:
        width, height = source.size
        if width * height > SOURCE_PIXELS:
            return None
        if source.format == "JPEG":
            factor = min(1.0, edge * 1.25 / max(source.size))
            source.draft("RGB", (max(1, int(width * factor)), max(1, int(height * factor))))
        source.load()
        # Libheif applies container transforms and pillow-heif resets the EXIF tag.
        # An EXIF-only HEIC needs that original orientation put back before transpose.
        if source.format == "HEIF" and source.info.get("original_orientation") not in (None, 1):
            transformed = _heif_container_transform(path)
            if transformed is None:
                return None
            if not transformed:
                source.getexif()[274] = source.info["original_orientation"]
        upright = ImageOps.exif_transpose(source)
        if upright.info.get("icc_profile"):
            try:
                profile = ImageCms.getOpenProfile(io.BytesIO(upright.info["icc_profile"]))
                return ImageCms.profileToProfile(upright, profile, ImageCms.createProfile("sRGB"), outputMode="RGB")
            except (ImageCms.PyCMSError, OSError, TypeError, ValueError):
                pass
        return upright.convert("RGB")


def render_preview(path: Path, kind: str, quality: str) -> tuple[bytes, int, int] | None:
    edge, jpeg_quality = QUALITIES[quality]
    try:
        image = (_extract_video_frame(path, max_pixels=SOURCE_PIXELS)
                 if kind == "video" else _photo(path, kind, edge))
        if image is None:
            return None
        with image:
            image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
            image.info.clear()
            output = io.BytesIO()
            image.save(output, format="JPEG", quality=jpeg_quality, optimize=True, progressive=True)
            return output.getvalue(), image.width, image.height
    except (OSError, ValueError, Image.DecompressionBombError, subprocess.TimeoutExpired):
        return None
