"""Pure inference in a disposable process. Only the controller owns the index."""
from __future__ import annotations

import contextlib
import contextvars
import importlib
import multiprocessing as mp
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator

from . import accel
from .faults import Fault


class Busy(Fault, RuntimeError):
    codes = ("compute_busy",)

    def __init__(self, message: str) -> None:
        super().__init__(message, self.codes[0])


@contextlib.contextmanager
def lease(path: Path, shared: bool = False) -> Iterator[None]:
    """The open handle owns the lease. Never unlink it or trust a recorded PID."""
    with path.open("a+b") as f:
        try:
            if sys.platform == "win32":
                import ctypes
                import msvcrt
                kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                overlap = ctypes.create_string_buffer(64)
                handle = ctypes.c_void_p(msvcrt.get_osfhandle(f.fileno()))
                if not kernel.LockFileEx(handle, 1 if shared else 3, 0, 1, 0, overlap):
                    raise ctypes.WinError(ctypes.get_last_error())
            else:
                import fcntl
                mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
                fcntl.flock(f, mode | fcntl.LOCK_NB)
        except OSError as exc:
            raise Busy("E_BUSY") from exc
        yield


def accelerator(shared: bool = True) -> Any:
    return lease(Path(tempfile.gettempdir()) / "sorta-accelerator.lock", shared)


def writer(database: Path) -> Any:
    return lease(Path(str(database.resolve()) + ".writer.lock"))


def failure(exc: Exception) -> str:
    msg = str(exc).lower()
    if isinstance(exc, (ImportError, FileNotFoundError)):
        return "missing"
    if ("cuda" in msg and "out of memory" in msg) or type(exc).__name__ == "OutOfMemoryError":
        return "oom"
    if any(x in msg for x in ("cuda error", "cuda unavailable", "cublas_status", "cudnn_status", "cuda failure")):
        return "cuda"
    return "invalid"


def _serve(pipe: Any, mode: str) -> None:
    if not pipe.poll(30) or pipe.recv() != "ready":
        return
    os.environ["SORTA_DEVICE"] = mode
    accel.managed = True
    models: dict[int, Any] = {}
    while True:
        try:
            key, module, name, args, method, inputs = pipe.recv()
        except EOFError:
            return
        try:
            accel.reset_observation()
            if key not in models:
                factory = getattr(importlib.import_module(module), name)
                models[key] = factory(*args)
            model = models[key]
            result = None if not method else getattr(model, method)(*inputs)
            pipe.send(("ok", result, accel.observation()))
        except Exception as exc:
            code = failure(exc)
            pipe.send((code, None, ("unknown", code)))
            if code == "cuda":
                return


class Interrupted(Fault, RuntimeError):
    codes = ("compute_stopped",)

    def __init__(self, message: str) -> None:
        super().__init__(message, self.codes[0])


class Worker:
    def __init__(self, cancelled: Callable[[], bool] = lambda: False) -> None:
        self.cancelled = cancelled
        self.mode = accel.intent()
        self.process: Any = None
        self.release: Any = None
        self.pipe: Any = None
        self.restarted = False
        self.reason = ""
        self.lock = threading.RLock()
        self.stopped = False
        self.last: tuple[str, str] | None = None
        self.keys: list[tuple[Any, tuple[Any, ...]]] = []
        self.remaining = 4
        self.idle_seconds = 0.0
        self.timer: threading.Timer | None = None
        self.requested = self.mode

    def _expire(self) -> None:
        with self.lock:
            if self.timer is threading.current_thread():
                self.close()

    def check(self) -> None:
        if self.stopped or self.cancelled():
            raise Interrupted(self.reason or "cancelled")

    def close(self) -> None:
        with self.lock:
            if self.timer:
                self.timer.cancel()
                self.timer = None
            if self.process is not None:
                self.pipe.close()
                if self.release:
                    self.release()
                    self.release = None
                if self.process.is_alive():
                    self.process.kill()
                self.process.join(5)
                self.process.close()
                self.process = None

    def _start(self) -> None:
        from .doctor import _own_process
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        p = ctx.Process(target=_serve, args=(child, self.mode), daemon=True)
        p.start()
        child.close()
        self.process = p
        try:
            self.release = _own_process(SimpleNamespace(_handle=p.sentinel))  # type: ignore[arg-type]
            self.pipe.send("ready")
        except BaseException:
            self.close()
            raise

    def call(self, request: Any, split: bool = False) -> Any:
        with self.lock:
            if self.requested != accel.intent():
                self.close()
                self.requested = self.mode = accel.intent()
                self.reason = ""
                self.stopped = self.restarted = False
                self.remaining = 4
            try:
                return self._call(request, split)
            finally:
                if self.idle_seconds and self.process is not None:
                    if self.timer:
                        self.timer.cancel()
                    self.timer = threading.Timer(self.idle_seconds, self._expire)
                    self.timer.daemon = True
                    self.timer.start()

    def _call(self, request: Any, split: bool) -> Any:
        with accelerator():
            while not self.stopped and not self.cancelled():
                if self.process is None:
                    self._start()
                try:
                    self.pipe.send(request)
                    deadline = time.monotonic() + (900 if not request[4] else 600)
                    while not self.pipe.poll(.1):
                        if self.cancelled():
                            self.close()
                            raise Interrupted("cancelled")
                        if time.monotonic() >= deadline or not self.process.is_alive():
                            raise EOFError
                    code, value, observed = self.pipe.recv()
                except (EOFError, OSError):
                    code = "crash"
                if self.cancelled():
                    self.close()
                    raise Interrupted("cancelled")
                if code == "ok":
                    device, reason = observed
                    if device != "unknown":
                        self.last = (device, self.reason or reason)
                        accel.record(*self.last)
                    return value
                if code not in ("crash", "cuda", "oom"):
                    raise ValueError(code)
                if code == "oom" and split and self.remaining and len(request[5][0]) > 1:
                    self.remaining -= 1
                    paths = request[5][0]
                    cut = len(paths) // 2
                    return (self.call((*request[:5], (paths[:cut],))) +
                            self.call((*request[:5], (paths[cut:],))))
                self.close()
                if code != "oom" and not self.restarted:
                    self.restarted = True
                    continue
                if self.mode == "auto":
                    import logging

                    from . import i18n
                    self.mode = "cpu"
                    self.reason = code
                    logging.getLogger(__name__).warning(
                        i18n.cli_text("cli.run.degraded", "en", reason=code))
                    continue
                self.stopped = True
                self.reason = code
            raise Interrupted(self.reason or "cancelled")

    def build(self, factory: Any, *args: Any) -> Any:
        with self.lock:
            key = (factory, args)
            if key not in self.keys:
                self.keys.append(key)
            header = (self.keys.index(key), factory.__module__, factory.__name__, args)
        self.call((*header, "", ()))

        def invoke(*inputs: Any) -> Any:
            return self.call((*header, "__call__", inputs))

        if factory.__name__ == "clip_classifier":
            from .landmarks import CachingFeatureClassifier

            def encode(paths: list[str]) -> list[Any]:
                rows = []
                for start in range(0, len(paths), 32):
                    rows.extend(self.call((*header, "encode", (paths[start:start + 32],)), split=True))
                return rows

            return CachingFeatureClassifier(
                encode=encode,
                score=lambda feats, prompts: self.call((*header, "score", (feats, prompts))))
        return invoke


current: contextvars.ContextVar[Worker | None] = contextvars.ContextVar("inference", default=None)


@contextlib.contextmanager
def processing(database: Path, cancelled: Callable[[], bool] = lambda: False) -> Iterator[Worker]:
    with writer(database), computing(cancelled) as worker:
        yield worker


@contextlib.contextmanager
def computing(cancelled: Callable[[], bool] = lambda: False) -> Iterator[Worker]:
    with accelerator():
        worker = Worker(cancelled)
        token = current.set(worker)
        try:
            yield worker
        finally:
            current.reset(token)
            worker.close()
