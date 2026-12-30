"""Exercise the path-only activation contract with a disposable Windows layout."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sorta import profiles

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows target layout")


def layout(tmp_path):
    base = tmp_path / "lib"
    base.mkdir()
    (base / "onnxruntime").mkdir()
    (base / "onnxruntime" / "old.dll").write_bytes(b"fixture")
    (base / "onnxruntime-1.dist-info").mkdir()
    (base / "sorta").mkdir()
    python = tmp_path / "python" / "python.exe"
    pointer = python.parent / "Lib/site-packages/_sorta_lib.pth"
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(b"../../../lib\n")
    args = ["uv", "pip", "install", "--python", str(python), "--target", str(base),
            "--reinstall", "onnxruntime-gpu>=1.27"]
    return pointer, args


@pytest.mark.parametrize("failure", ["disk", "download", "broken", "mixed", "interrupt", "lock"])
def test_failed_activation_preserves_last_good(monkeypatch, tmp_path, failure):
    pointer, args = layout(tmp_path)
    previous = pointer.read_bytes()
    monkeypatch.setattr(profiles.shutil, "disk_usage",
                        lambda _: SimpleNamespace(free=0 if failure == "disk" else 2**40))

    def runner(command, **kwargs):
        if "--target" in command:
            target = Path(command[command.index("--target") + 1])
            assert not (target / "onnxruntime" / "old.dll").exists()
            if failure == "interrupt":
                raise OSError("interrupted")
            if failure == "mixed":
                (target / "onnxruntime-1.dist-info").mkdir()
            (target / "onnxruntime_gpu-2.dist-info").mkdir()
            return SimpleNamespace(returncode=int(failure == "download"))
        return SimpleNamespace(returncode=int(failure == "broken"))

    monkeypatch.setattr(profiles.launch, "run", runner)
    if failure == "lock":
        original = os.replace

        def locked(src, dst):
            if Path(dst) == pointer:
                raise PermissionError
            return original(src, dst)

        monkeypatch.setattr(os, "replace", locked)
    if failure in ("interrupt", "lock"):
        with pytest.raises(OSError):
            profiles.staged(args)
    else:
        assert profiles.staged(args) == 1
    assert pointer.read_bytes() == previous
    assert not list(tmp_path.glob("profile-*"))
    assert (tmp_path / "lib/onnxruntime/old.dll").read_bytes() == b"fixture"


def test_gpu_then_cpu_then_gpu(monkeypatch, tmp_path):
    pointer, args = layout(tmp_path)
    monkeypatch.setattr(profiles.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**40))
    active = []

    def runner(command, **kwargs):
        if "--target" in command:
            folder = Path(command[command.index("--target") + 1])
            assert (folder / "sorta").is_dir()
            assert not list(folder.glob("onnxruntime*"))
            pkg = "onnxruntime_gpu" if "gpu" in command[-1] else "onnxruntime"
            (folder / (pkg + "-1.dist-info")).mkdir()
        else:
            assert command[-1] == ("verified-cpu" if len(active) == 1 else "verified-cuda")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(profiles.launch, "run", runner)
    for pkg in ("onnxruntime-gpu", "onnxruntime", "onnxruntime-gpu"):
        assert profiles.staged([*args[:-1], pkg]) == 0
        active.append((pointer.parent / pointer.read_text().strip()).resolve())
    assert len(set(active)) == 3 and all(p.is_dir() for p in active)
