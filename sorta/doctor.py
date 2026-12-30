"""On-demand checks. Only fixed keys and verdicts cross the report boundary."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

BASIC_KEYS = "runtime profile models geo preview scratch exiftool".split()
KEYS = BASIC_KEYS + "vlm jpeg heic video driver torch onnx".split()
VALUES = frozenset("installed missing available unavailable mixed mismatch complete incomplete failed verified-cuda verified-cpu cpu-fallback unknown".split())


def report(data: Any) -> dict[str, str]:
    if not isinstance(data, dict):
        return {}
    return {k: data[k] for k in KEYS if type(data.get(k)) is str and data[k] in VALUES}


def support(results: Any, local: dict[str, Any], checked: int, policy: str, state: str) -> dict[str, Any]:
    import re

    from . import __version__, install
    checks = report(results)
    versions = local.get("versions")
    safe = {}
    if isinstance(versions, dict):
        for name in ("torch", "torchvision", "onnxruntime", "onnxruntime-gpu", "insightface"):
            version = versions.get(name)
            if isinstance(version, str) and re.fullmatch(r"[0-9]+(?:[.][0-9]+){1,3}(?:[+]cu[0-9]+|[+]cpu)?", version):
                safe[name] = version
    kind = install.install_kind()
    advice = {"installed": "validate-separate-setup", "checkout": "validate-one-uv-extra",
              "tool": "validate-separate-tool"}
    reasons = {k: v for k, v in checks.items() if v in (
        "mixed", "failed", "incomplete", "mismatch", "cpu-fallback", "missing", "unknown", "unavailable")}
    optional = {"optional_vlm": "Install the separate vlm extra and local Qwen weights"} if (
        checks.get("vlm") in ("missing", "mismatch")) else {}
    return dict(**optional, version=__version__, installation=kind, versions=safe, checked_utc=checked,
                reasons=reasons,
                policy=policy, state=state, source="doctor", checks=checks,
                next_step=advice[kind] if checks.get("profile") == "mixed" else
                "retry" if state != "done" or "failed" in checks.values() else "review")


def torch_check() -> str:
    import torch

    from . import accel
    device = accel.torch_device(torch)
    x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    y = x.to(device)
    z = y @ y.T
    if z.device.type != device or not torch.equal(z.cpu(), x @ x.T):
        return "failed"
    return {"cuda": "verified-cuda", "cpu": "verified-cpu"}.get(device, "available")


def onnx_check(folder: Path) -> str:
    import numpy as np
    import onnx
    import onnxruntime as ort

    from . import accel, faces
    if accel.intent() != "cpu":
        faces._enable_cuda_dll_dirs()
    h = onnx.helper
    x, y = [h.make_tensor_value_info(n, onnx.TensorProto.FLOAT, [32, 32]) for n in ("x", "y")]
    graph = h.make_graph([h.make_node("MatMul", ["x", "x"], ["y"])], "probe", [x], [y])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    opts = ort.SessionOptions()
    opts.enable_profiling = True
    opts.profile_file_prefix = str(folder / "trace")
    opts.intra_op_num_threads = 1
    providers = accel.onnx_providers(ort)
    session = ort.InferenceSession(model.SerializeToString(), opts, providers=providers)
    session.disable_fallback()
    a = np.arange(1024, dtype=np.float32).reshape(32, 32) % 7
    out = session.run(None, {"x": a})[0]
    trace = json.loads(Path(session.end_profiling()).read_bytes())
    if not np.array_equal(out, a @ a):
        return "failed"
    used = {e["args"]["provider"] for e in trace if e.get("cat") == "Node"
            and e.get("args", {}).get("op_name") == "MatMul" and "provider" in e["args"]}
    if used == {accel.CUDA_PROVIDER}:
        return "verified-cuda"
    if used == {accel.CPU_PROVIDER}:
        if accel.intent() == "gpu":
            return "failed"
        return "cpu-fallback" if accel.intent() == "auto" and accel.cuda_provider_available(ort) else "verified-cpu"
    return "unknown"


def probe(folder: Path, full: bool) -> None:
    import importlib.metadata as md
    import tempfile

    from . import __version__, diagnostics, imaging, tiers

    def installed(package: str) -> bool:
        try:
            md.version(package)
            return True
        except md.PackageNotFoundError:
            return False

    def profile() -> str:
        a, b = installed("onnxruntime"), installed("onnxruntime-gpu")
        return "mixed" if a and b else "installed" if a or b else "missing"

    def media(fmt: str) -> str:
        from PIL import Image
        if fmt == "HEIF":
            import pillow_heif
            pillow_heif.register_heif_opener()
            path = Path(__file__).parent / "data" / "synthetic-green.heic"
        else:
            path = folder / fmt
            Image.new("RGB", (64, 64)).save(path, format=fmt)
        with Image.open(path) as im:
            im.load()
        return "available"

    def video() -> str:
        import av
        return "available" if "h264" in av.codecs_available else "unavailable"

    def exif() -> str:
        from . import launch
        from .exif import resolve_exiftool
        tool = resolve_exiftool()
        if not tool:
            return "missing"
        if not full:
            return "installed"
        res = launch.run([tool, "-ver"], timeout=8, hide_window=True, capture_output=True)
        return "available" if not res.returncode and res.stdout.strip() else "failed"

    def writable() -> str:
        with tempfile.TemporaryFile(dir=folder) as f:
            f.write(b"ok")
        return "available"

    states = tiers.tier_states()
    checks: dict[str, Any] = {
        "runtime": lambda: "installed" if md.version("sorta") == __version__ else "mismatch",
        "profile": profile,
        "models": lambda: "complete" if all(not t.missing_weights for t in states) else "incomplete",
        "geo": lambda: "available" if diagnostics.geo_data_health().available else "missing",
        "preview": lambda: "available" if imaging.preview_dir().is_dir() else "missing",
        "scratch": writable,
        "exiftool": exif,
    }
    if full:
        from . import accel, launch
        versions = {}
        for package in ("sorta", "torch", "torchvision", "onnxruntime", "onnxruntime-gpu", "insightface"):
            if installed(package):
                versions[package] = md.version(package)
        local: dict[str, Any] = dict(python=sys.version.split()[0], policy=accel.intent(), versions=versions,
                     tiers={t.key: t.ready for t in states})
        import importlib.util
        spec = importlib.util.find_spec("onnxruntime")
        if spec and spec.origin:
            origin = Path(spec.origin).resolve()
            local["ort_match"] = [pkg for pkg in ("onnxruntime", "onnxruntime-gpu")
                                  if installed(pkg) and origin == Path(str(md.distribution(pkg).locate_file(
                                      "onnxruntime/__init__.py"))).resolve()]
        try:
            raw = launch.run(["nvidia-smi", "--query-gpu=driver_version,memory.total,memory.free",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=5, hide_window=True)
            driver, total, free = raw.stdout.splitlines()[0].split(",")
            local.update(driver=driver, total_mb=int(total), free_mb=int(free))
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            pass
        (folder / "local").write_text(json.dumps(local), encoding="ascii")
        def vlm() -> str:
            from packaging.specifiers import SpecifierSet
            requirements = {"transformers": ">=5.27.1,<6", "accelerate": ">=1.16",
                            "qwen-vl-utils": ">=0.0.8"}
            for package, specifier in requirements.items():
                if not installed(package):
                    return "missing"
                if md.version(package) not in SpecifierSet(specifier):
                    return "mismatch"
            return "installed"

        checks.update(vlm=vlm, jpeg=lambda: media("JPEG"), heic=lambda: media("HEIF"), video=video,
                      driver=lambda: "available" if diagnostics.NvidiaCard(
                          present="driver" in local, driver=local.get("driver")).usable else "unavailable",
                      torch=torch_check, onnx=lambda: onnx_check(folder))
    result = {}
    for key, check in checks.items():
        try:
            result[key] = check()
        except ImportError:
            result[key] = "missing"
        except Exception:
            result[key] = "failed"
        temp = folder / "next"
        temp.write_text(json.dumps(report(result)), encoding="ascii")
        for attempt in range(5):
            try:
                temp.replace(folder / "result")
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(.025)


def read_result(folder: Path) -> dict[str, str]:
    try:
        with (folder / "result").open("rb") as f:
            return report(json.loads(f.read(4096)))
    except (OSError, ValueError, RecursionError):
        return {}


def _own_process(proc: subprocess.Popen[Any]) -> Any:
    """Assign the waiting child to a kill-on-close Windows job before releasing it."""
    if sys.platform != "win32":
        return lambda: None
    import ctypes as c
    from ctypes import wintypes as w

    class Limits(c.Structure):
        _fields_ = [("times", c.c_longlong * 2), ("flags", w.DWORD),
                    ("working_set", c.c_size_t * 2), ("count", w.DWORD),
                    ("affinity", c.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD)]

    class Extended(c.Structure):
        _fields_ = [("limits", Limits), ("io", c.c_ulonglong * 6), ("memory", c.c_size_t * 4)]

    k = c.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = w.HANDLE
    k.SetInformationJobObject.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    k.CloseHandle.argtypes = [w.HANDLE]
    handle = k.CreateJobObjectW(None, None)
    if not handle:
        raise c.WinError(c.get_last_error())
    limits = Extended()
    limits.limits.flags = 0x2000
    if not (k.SetInformationJobObject(handle, 9, c.byref(limits), c.sizeof(limits))
            and k.AssignProcessToJobObject(handle, int(getattr(proc, "_handle")))):
        error = c.get_last_error()
        k.CloseHandle(handle)
        raise c.WinError(error)
    return lambda: k.CloseHandle(handle)


class Job:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.state = "unknown"
        self.results: dict[str, str] = {}
        self.last: dict[str, Any] = {}
        self.local: dict[str, Any] = {}
        self.number = 0
        self.started = 0.0
        self.checked = 0

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            age = int(time.monotonic() - self.started) if self.started else 0
            from .diagnostics import last_gpu_observation
            observed: dict[str, Any] = {}
            stale = age > 3600 or any(
                data.get("reason") in ("oom", "cuda", "crash") and data.get("at", 0) >= self.checked
                for data in self.last.values())
            if last_gpu_observation:
                when, torch_cuda, ort_cuda, degraded = last_gpu_observation
                observed = dict(age=int(time.monotonic() - when), torch_cuda=torch_cuda,
                                ort_cuda=ort_cuda, degraded=degraded)
                stale |= when > self.started and degraded
            stale |= self.local.get("policy", "auto") != os.getenv("SORTA_DEVICE", "auto").lower().strip()
            from . import accel
            try:
                policy = accel.intent()
            except ValueError:
                policy = "unknown"
            return dict(job=self.number, total=len(KEYS), observed=observed, policy=policy,
                        support=support(self.results, self.local, self.checked, policy,
                                        "stale" if stale else self.state),
                        state="stale" if stale and self.state == "done" else self.state,
                        age=age, checks=report(self.results), last=self.last.copy(), local=self.local.copy())

    def start(self, full: bool = True) -> None:
        with self.lock:
            if self.state == "running":
                return
            self.state = "running"
            self.results = {}
            self.local = {"policy": os.getenv("SORTA_DEVICE", "auto").lower().strip()}
            self.started = time.monotonic()
            self.checked = int(time.time())
            self.number += 1
            self.stop.clear()
            self.thread = threading.Thread(target=self._run, args=(full,), daemon=True)
            self.thread.start()

    def _run(self, full: bool) -> None:
        state = "failed"
        try:
            from contextlib import nullcontext

            from .recovery import Busy, accelerator
            try:
                with accelerator(False) if full else nullcontext():
                    state = self._child(full)
            except Busy:
                state = "busy"
        except Exception:
            pass
        finally:
            with self.lock:
                self.state = "cancelled" if self.stop.is_set() else state
                if self.state == "cancelled":
                    self.results.clear()
                    self.local.clear()

    def _child(self, full: bool) -> str:
        import tempfile

        from . import diagnostics, launch
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            env = diagnostics._probe_env()
            env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
            cmd = ("import sys; sys.stdin.buffer.read(1) == b'1' or sys.exit(1); "
                   "from sorta.doctor import probe, Path; probe(Path(sys.argv[1]), sys.argv[2]=='1')")
            proc = launch.popen([sys.executable, "-c", cmd, tmp, str(int(full))],
                                hide_window=True, env=env, cwd=tmp, stdin=subprocess.PIPE, start_new_session=os.name != 'nt',
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            release = None
            try:
                release = _own_process(proc)
                if self.stop.is_set() or proc.stdin is None:
                    return "cancelled"
                proc.stdin.write(b"1")
                proc.stdin.close()
                progress = time.monotonic()
                count = 0
                while True:
                    code = proc.poll()
                    data = read_result(folder)
                    if len(data) > count:
                        count = len(data)
                        progress = time.monotonic()
                    if data and not self.stop.is_set():
                        with self.lock:
                            self.results = data
                    if code is not None:
                        if code == 0 and full:
                            with (folder / "local").open("rb") as f:
                                info = json.loads(f.read(4096))
                            if isinstance(info, dict):
                                with self.lock:
                                    self.local = info
                        return "done" if code == 0 and set(data) == set(KEYS if full else BASIC_KEYS) else "failed"
                    if self.stop.wait(.15):
                        return "cancelled"
                    if time.monotonic() - self.started > 300 or time.monotonic() - progress > 150:
                        return "timeout"
            finally:
                if release:
                    release()
                    if sys.platform == "win32":
                        proc.wait(timeout=2)
                if proc.poll() is None:
                    if sys.platform != "win32":
                        import signal
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        proc.kill()
                    proc.wait(timeout=2)

    def close(self) -> None:
        self.stop.set()
        if hasattr(self, "thread"):
            self.thread.join(3)


job = Job()
