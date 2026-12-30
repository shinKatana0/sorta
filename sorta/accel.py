"""F214: the one place that asks the machine what it can compute on.

SORTA_DEVICE defaults to auto. Explicit CPU bypasses acceleration.
Required GPU refuses a missing CUDA backend.

    torch          CUDA -> MPS -> CPU
    onnxruntime    CUDA -> CoreML -> CPU

Automatic mode allows a CPU-only host.

**Windows and Linux must not feel this**, which is the load-bearing requirement and not
the speed. Wherever CUDA is in the picture the rules below are the code they replace:
CUDA is asked FIRST, `onnx_providers` returns the historical pair in every case but a
runtime that offers CoreML and no CUDA, and `CpuFallback` re-raises everything on CUDA.

None of this has run on real Apple hardware — there is no Mac here, and the macOS
runner in `check.yml` reaches CI only on the first push. What that runner cannot answer
either is whether MPS and CoreML give the SAME VERDICTS as the CPU: F105's
`vision-sdpa` moved 7-11 verdicts out of 300 on a question that was formally identical,
and a different device is the same class of change. `scripts/probe_accelerator.py` is
the part of that comparison a runner can do; the collection-sized part is unmeasured.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from typing import Any, Callable, Sequence, TypeVar

_log = logging.getLogger(__name__)

CPU = "cpu"
CUDA = "cuda"
MPS = "mps"

CUDA_PROVIDER = "CUDAExecutionProvider"
COREML_PROVIDER = "CoreMLExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"

# The list every onnxruntime session in this project has asked for since the CUDA
# profile shipped, kept as a constant so that "unchanged on Windows and Linux" is one
# object rather than four spellings of one.
CUDA_PROVIDERS = (CUDA_PROVIDER, CPU_PROVIDER)
COREML_PROVIDERS = (COREML_PROVIDER, CPU_PROVIDER)

T = TypeVar("T")


_observation = threading.local()
managed = False
_clip: dict[tuple[str, str, str], Any] = {}


def clip_bundle(library: Any, model: str, weights: str, device: str) -> Any:
    key = (model, weights, device)
    if managed and key in _clip:
        return _clip[key]
    result = library.create_model_and_transforms(model, pretrained=weights, device=device)
    if managed and device in (CPU, CUDA):
        _clip.clear()
        _clip[key] = result
    return result


def record(device: str, reason: str = "") -> None:
    _observation.device = device
    _observation.reason = reason


def reset_observation() -> None:
    _observation.device = "unknown"
    _observation.reason = ""


def observation() -> tuple[str, str]:
    return getattr(_observation, "device", "unknown"), getattr(_observation, "reason", "")


def bounded_batches(indices: list[int], limit: int, encode: Callable[[list[int]], T],
                    oom: type[BaseException], budget: list[int] | None = None) -> list[T]:
    """Retry a failed pure inference once in halves, before publishing any rows."""
    chunks: list[T] = []
    for start in range(0, len(indices), limit):
        block = indices[start:start + limit]
        try:
            chunks.append(encode(block))
            continue
        except oom:
            if len(block) < 2 or (budget is not None and not budget[0]):
                raise
        # Leave the exception scope to release the failed tensor's traceback.
        if budget is not None:
            budget[0] -= 1
        cut = len(block) // 2
        _log.warning("CLIP: out of memory. Retrying in two smaller batches.")
        chunks.extend((encode(block[:cut]), encode(block[cut:])))
    return chunks


def batch_limit(total_bytes: int) -> int:
    """Conservative upper bound for CLIP when several models share a card."""
    gib = total_bytes / (1024 ** 3)
    return 8 if gib <= 6 else 16 if gib <= 8 else 32 if gib <= 12 else 64 if gib <= 16 else 128


def intent() -> str:
    """Process-scoped preference for the optional accelerator."""
    value = os.getenv("SORTA_DEVICE", "auto").strip().lower()
    if value not in ("auto", "cpu", "gpu"):
        raise ValueError("SORTA_DEVICE must be auto, cpu or gpu")
    return value


def validate_faces(app: Any) -> None:
    if intent() == "cpu":
        return
    models = getattr(app, "models", {})
    if not models and intent() == "gpu":
        raise RuntimeError("Faces: GPU sessions unavailable")
    for model in models.values():
        session = getattr(model, "session", None)
        if session is None or CUDA_PROVIDER not in session.get_providers():
            if intent() == "gpu":
                raise RuntimeError("Faces: CUDA unavailable. Retry with SORTA_DEVICE=cpu.")
            _log.warning("Faces: CUDA unavailable for a model. Check Doctor.")
        elif intent() == "gpu":
            session.disable_fallback()


def _mps_available(torch: Any) -> bool:
    """Does this torch have a working Metal backend?

    Wrapped whole: `torch.backends.mps` is missing on old builds and `is_available()`
    may raise on a build compiled without Metal. Both mean no MPS, and neither is a
    reason to take a stage down.
    """
    try:
        backend = getattr(torch.backends, "mps", None)
        return bool(backend is not None and backend.is_available())
    except Exception:
        return False


def _import_torch() -> Any:
    import torch

    return torch


def torch_device(torch: Any | None = None) -> str:
    """The device a torch stage runs on: CUDA -> MPS -> CPU.

    `torch` is an argument because every caller has already imported it locally (this
    module must import without torch installed), and because it is what lets the choice
    be tested without a GPU, a Mac, or a monkeypatched `sys.modules`.

    The CUDA branch is deliberately the untouched original line, exceptions and all: a
    `torch.cuda.is_available()` that raises used to take the stage down, and this
    feature is not the place to change what a broken CUDA install does.
    """
    torch = _import_torch() if torch is None else torch
    if intent() == "cpu":
        return CPU
    if torch.cuda.is_available():
        return CUDA
    if intent() == "gpu":
        raise RuntimeError("PyTorch: CUDA unavailable. Retry with SORTA_DEVICE=cpu.")
    if _mps_available(torch):
        return MPS
    return CPU


def torch_dtype(torch: Any, device: str) -> Any:
    """`float16` on CUDA, `float32` everywhere else — the rule that already shipped.

    MPS deliberately gets `float32`: half precision on Metal is a different question
    from which device to run on, it would move verdicts, and nobody here can measure by
    how much (see the module docstring).
    """
    return torch.float16 if device == CUDA else torch.float32


def available_providers(onnxruntime: Any | None = None) -> tuple[str, ...]:
    """The execution providers this onnxruntime build offers, or () if it cannot say.

    An absent or broken onnxruntime is CPU semantics, the reading `faces` has given it
    since the parallel-sessions work.
    """
    try:
        runtime = onnxruntime
        if runtime is None:
            import onnxruntime as installed

            runtime = installed
        return tuple(runtime.get_available_providers())
    except Exception:
        return ()


def cuda_provider_available(onnxruntime: Any | None = None) -> bool:
    """Is onnxruntime built with CUDA here? (The GPU profile installs onnxruntime-gpu.)

    Sizes the parallel inference sessions of the faces stage, which is a different
    question from which providers to ask for: a CoreML machine keeps the single-session
    default until somebody measures Metal.
    """
    return intent() != "cpu" and CUDA_PROVIDER in available_providers(onnxruntime)


def onnx_providers(onnxruntime: Any | None = None) -> list[str]:
    """The provider list for an onnxruntime session: CUDA -> CoreML -> CPU.

    A runtime that offers NEITHER is handed `[CUDA, CPU]` as well, and that is the case
    worth stating out loud: returning `[CPU]` there would be tidier, and tidier is not
    the requirement. onnxruntime hands such a session the CPU itself, so a CPU-only
    Windows machine must make the same call it made before this module, byte for byte.
    """
    if intent() == "cpu":
        return [CPU_PROVIDER]
    available = available_providers(onnxruntime)
    if intent() == "gpu":
        if CUDA_PROVIDER not in available:
            raise RuntimeError("ONNX: CUDA unavailable. Retry with SORTA_DEVICE=cpu.")
        return [CUDA_PROVIDER]
    if CUDA_PROVIDER in available:
        return list(CUDA_PROVIDERS)
    if COREML_PROVIDER in available:
        return list(COREML_PROVIDERS)
    return list(CUDA_PROVIDERS)


# An accelerator saying "not this operation" rather than "your code is wrong". MPS
# raises NotImplementedError for an operator it has no kernel for ("The operator
# 'aten::...' is not currently implemented for the MPS device") and a RuntimeError that
# names the backend for the rest. Anything else is a bug in the stage and has to keep
# looking like one.
_MPS_FAILURE = re.compile(r"\bmps\b|\bmetal\b|not currently implemented", re.IGNORECASE)


def is_accelerator_failure(exc: BaseException) -> bool:
    """Is this the accelerator refusing the work, rather than the work being wrong?"""
    if isinstance(exc, NotImplementedError):
        return True
    return bool(_MPS_FAILURE.search(str(exc)))


class CpuFallback:
    """A stage's torch device, and its one-way retreat to the CPU.

    MPS is not a smaller CUDA: an operator a model needs may have no Metal kernel, and
    that shows up at the first call rather than at load time, so a device chosen
    successfully can still refuse the work halfway into a stage.

    On CUDA nothing is caught. A stage quietly finishing on the CPU at a tenth of the
    speed is a worse outcome than the failure it hid, and "Windows and Linux feel
    nothing" is this feature's first requirement.

    The retreat happens once. `move` is what puts the caller's model on the CPU (the
    device string alone does not move weights), and a second failure propagates.
    """

    def __init__(self, device: str, move: Callable[[str], None] | None = None,
                 *, what: str = "the stage") -> None:
        self.device = device
        self._move = move
        self._what = what

    def run(self, work: Callable[[str], T]) -> T:
        """Run `work(device)`, retreating to the CPU once if the accelerator refuses."""
        try:
            result = work(self.device)
            _observation.device = self.device
            return result
        except Exception as exc:
            if self.device in (CPU, CUDA) or not is_accelerator_failure(exc):
                raise
            _log.warning(
                "%s: the %s device refused an operation (%s: %s) — continuing on the "
                "CPU for the rest of this run",
                self._what, self.device, type(exc).__name__, exc)
            self.device = CPU
            if self._move is not None:
                self._move(CPU)
            result = work(CPU)
            _observation.device = CPU
            _observation.reason = "unsupported operator"
            return result


def describe(torch: Any | None = None, onnxruntime: Any | None = None) -> str:
    """One line naming what this machine offers — what the macOS CI step prints.

    Deliberately a string and not a dataclass: its only readers are a person looking at
    a runner's log and the probe script beside it. `sorta doctor` is where this belongs
    for a user, and it is not this feature's to change.
    """
    try:
        torch = _import_torch() if torch is None else torch
        device = torch_device(torch)
        cuda = bool(torch.cuda.is_available())
        mps = _mps_available(torch)
    except Exception as exc:
        device, cuda, mps = "?", False, False
        _log.warning("accel: torch unavailable (%s)", exc)
    providers = onnx_providers(onnxruntime)
    offered = available_providers(onnxruntime)
    return (f"torch device: {device} (cuda: {'yes' if cuda else 'no'}, "
            f"mps: {'yes' if mps else 'no'}); "
            f"onnxruntime providers requested: {', '.join(providers)}; "
            f"offered: {', '.join(offered) or '-'}")


def verdicts_agree(left: Sequence[float], right: Sequence[float],
                   tolerance: float = 1e-3) -> tuple[bool, float]:
    """(agree, largest gap) between two runs of the same scores on two devices.

    The part of the verdict comparison a runner with no photo collection can do: the
    same frames scored twice, on the CPU and on the accelerator, compared as numbers
    rather than trusted.
    """
    if len(left) != len(right):
        return False, float("inf")
    gap = max((abs(a - b) for a, b in zip(left, right)), default=0.0)
    return gap <= tolerance, gap
