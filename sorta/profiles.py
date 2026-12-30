"""An installed Windows profile switch publishes a path only after validation."""
from __future__ import annotations

import os
import shutil
import tempfile
import sys
import subprocess
from pathlib import Path
from typing import Callable, Sequence

from . import launch


def rollback(pointer: Path, expected: bytes) -> None:
    from .recovery import lease
    active = (pointer.parent / expected.decode("ascii").strip()).resolve()
    with lease(active.parent / "setup.lock"):
        previous = pointer.with_suffix(".previous").read_bytes()
        target = (pointer.parent / previous.decode("ascii").strip()).resolve()
        if target.parent != active.parent or not target.is_dir() or not (
                target.name.lower() == "lib" or target.name.lower().startswith("profile-")):
            raise ValueError("Invalid previous profile")
        activate(pointer, expected, target)


def activate(pointer: Path, previous: bytes, candidate: Path) -> None:
    if pointer.read_bytes() != previous:
        raise RuntimeError("The installed profile changed during setup")
    backup = pointer.with_suffix(".previous")
    temp = pointer.with_suffix(".pending")

    def persist(data: bytes) -> None:
        with temp.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

    persist(previous)
    temp.replace(backup)
    persist((os.path.relpath(candidate, pointer.parent) + "\n").encode("ascii"))
    temp.replace(pointer)


def staged(command: Sequence[str], cancelled: Callable[[], bool] = lambda: False) -> int:
    from .recovery import Busy, lease
    if sys.platform != "win32" or cancelled():
        return 1
    base = Path(command[command.index("--target") + 1]).resolve()
    try:
        with lease(base.parent / "setup.lock"):
            return _prepare(command, cancelled)
    except (Busy, subprocess.TimeoutExpired):
        return 1


def _prepare(command: Sequence[str], cancelled: Callable[[], bool]) -> int:
    args = list(command)
    python = Path(args[args.index("--python") + 1])
    target = args.index("--target") + 1
    base = Path(args[target]).resolve()
    pointer = python.parent / "Lib/site-packages/_sorta_lib.pth"
    if not pointer.is_file() or base.name.lower() != "lib":
        return 1
    previous = pointer.read_bytes()
    source = (pointer.parent / previous.decode("ascii").strip()).resolve()
    if source.parent != base.parent or not source.is_dir():
        return 1
    if source != base and not source.name.startswith("profile-"):
        return 1
    gpu = any(r.startswith("onnxruntime-gpu") for r in args)
    replace = "--reinstall" in args
    required = sum(f.stat().st_size for f in source.rglob("*") if f.is_file())
    if shutil.disk_usage(base.parent).free < required + (12 if gpu else 5) * 2**30:
        return 1
    candidate = Path(tempfile.mkdtemp(prefix="profile-", dir=base.parent))
    owned = candidate.stat()
    try:
        return _validate_profile(candidate, source, pointer, previous, args, target,
                                 python, gpu, replace, cancelled)
    finally:
        if (pointer.read_bytes() == previous and candidate.is_dir()
                and candidate.resolve() == candidate and owned.st_ino
                and os.path.samestat(owned, candidate.stat(follow_symlinks=False))):
            shutil.rmtree(candidate)


def _validate_profile(candidate: Path, source: Path, pointer: Path, previous: bytes,
                      args: list[str], target: int, python: Path, gpu: bool,
                      replace: bool, cancelled: Callable[[], bool]) -> int:
    ignore = shutil.ignore_patterns("onnxruntime*", "torch", "torch-*.dist-info",
                                    "torchvision*", "nvidia", "nvidia_*.dist-info")

    def skip(directory: str, files: list[str]) -> set[str]:
        return set(ignore(directory, files)) if replace and Path(directory) == source else set()

    shutil.copytree(source, candidate, dirs_exist_ok=True, ignore=skip)
    args[target] = str(candidate)
    if cancelled() or launch.run(args, check=False).returncode or cancelled():
        return 1
    # The installed interpreter still names the previous profile until commit.
    script = """
import sys, tempfile
from pathlib import Path
root, old = map(Path, sys.argv[1:3])
sys.path[:] = [str(root)] + [p for p in sys.path if p and Path(p).resolve() != old]
import torch, torchvision, onnxruntime, sorta
if not all(Path(m.__file__).resolve().is_relative_to(root) for m in (torch, torchvision, onnxruntime, sorta)): sys.exit(1)
from sorta.doctor import torch_check, onnx_check
with tempfile.TemporaryDirectory() as d:
    expected = sys.argv[3]
    if torch_check() != expected or onnx_check(Path(d)) != expected:
        sys.exit(1)
"""
    if not replace:
        gpu = any(candidate.glob("onnxruntime_gpu-*.dist-info"))
    if any(candidate.glob("onnxruntime-*.dist-info")) == gpu:
        return 1
    env = dict(os.environ, SORTA_DEVICE="gpu" if gpu else "cpu", HF_HUB_OFFLINE="1")
    test = [str(python), "-I", "-B", "-c", script, str(candidate), str(source),
            "verified-cuda" if gpu else "verified-cpu"]
    from .recovery import accelerator
    with accelerator(False):
        if launch.run(test, env=env, timeout=300, hide_window=True).returncode:
            return 1
        if cancelled():
            return 1
        activate(pointer, previous, candidate)
    return 0
