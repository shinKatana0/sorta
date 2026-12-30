import os
import time
from pathlib import Path

import pytest

from sorta import accel, doctor, recovery
from tests import waiting


@pytest.fixture(autouse=True)
def separate_temp(monkeypatch, tmp_path):
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def unstable(marker):
    def infer(value):
        if accel.intent() == "cpu":
            accel.record("cpu")
            return value
        with Path(marker).open("a") as out:
            out.write("x")
        os._exit(8)
    return infer


def test_recover_once(tmp_path, monkeypatch):
    monkeypatch.setenv("SORTA_DEVICE", "auto")
    with recovery.processing(tmp_path / "index") as worker:
        marker = tmp_path / "count"
        fn = worker.build(unstable, marker)
        assert fn(3) == 3 and fn(4) == 4
        assert marker.read_text() == "xx"
        assert accel.observation() == ("cpu", "crash")
        assert worker.restarted


def test_strict(tmp_path, monkeypatch):
    monkeypatch.setenv("SORTA_DEVICE", "gpu")
    with recovery.processing(tmp_path / "index") as worker:
        marker = tmp_path / "count"
        fn = worker.build(unstable, marker)
        for _ in range(2):
            with pytest.raises(recovery.Interrupted):
                fn(3)
        assert marker.read_text() == "xx"


def test_cancel_before_inference(tmp_path):
    with recovery.processing(tmp_path / "index", lambda: True) as worker:
        with pytest.raises(recovery.Interrupted):
            worker.build(unstable, tmp_path / "unused")
        assert not worker.restarted and worker.process is None


def test_lock_and_doctor(tmp_path):
    with recovery.processing(tmp_path / "index"):
        with pytest.raises(recovery.Busy), recovery.writer(tmp_path / "nested/../index"):
            pass
        with recovery.processing(tmp_path / "other"):
            check = doctor.Job()
            check.start()
            check.thread.join(waiting.timeout_s())
            assert check.state == "busy"


def test_late_result(monkeypatch):
    check = doctor.Job()

    def late(full):
        check.stop.wait(waiting.timeout_s())
        return "done"

    monkeypatch.setattr(check, "_child", late)
    check.start()
    check.close()
    assert check.state == "cancelled"


def test_private_report():
    report = doctor.support({"torch": {"trace": "PRIVATE"}},
                            {"versions": {"torch": "PRIVATE", "path": "PRIVATE"}},
                            int(time.time()), "cpu", "done")
    assert "PRIVATE" not in repr(report)


def test_order_and_budget():
    calls = []

    def encode(ids):
        calls.append(ids)
        if len(ids) == 4:
            raise MemoryError
        return ids

    budget = [1]
    assert accel.bounded_batches(list(range(7)), 4, encode, MemoryError, budget) == [
        [0, 1], [2, 3], [4, 5, 6]]
    with pytest.raises(MemoryError):
        accel.bounded_batches(list(range(4)), 4, encode, MemoryError, budget)
    assert len(calls) == 5
    with pytest.raises(MemoryError):
        accel.bounded_batches([1], 1, lambda _: encode([1] * 4), MemoryError)


@pytest.mark.parametrize("exc,reason", [(ImportError(), "missing"), (ValueError(), "invalid"),
                                       (RuntimeError("CUDA out of memory"), "oom"),
                                       (RuntimeError("CUDA error"), "cuda")])
def test_failure_class(exc, reason):
    assert recovery.failure(exc) == reason


def synthetic_classifier(marker):
    def infer(ids):
        with Path(marker).open("a") as log:
            log.write(accel.intent() + repr(ids) + "\n")
        if accel.intent() != "cpu" and max(ids) >= 3:
            raise RuntimeError("CUDA out of memory")
        accel.record("cuda" if accel.intent() != "cpu" else "cpu")
        return ids

    return infer


def test_split_keeps_successful_half(monkeypatch, tmp_path):
    monkeypatch.setenv("SORTA_DEVICE", "auto")
    with recovery.processing(tmp_path / "index") as worker:
        marker = tmp_path / "calls"
        worker.build(synthetic_classifier, marker)
        result = worker.call((0, __name__, "synthetic_classifier", (marker,), "__call__", ([1, 2, 3],)), split=True)
        assert result == [1, 2, 3]
        assert marker.read_text().splitlines() == ["auto[1, 2, 3]", "auto[1]", "auto[2, 3]", "cpu[2, 3]"]
        assert accel.observation() == ("cpu", "oom")
        assert not worker.restarted


def test_invalid_features_are_never_cached():
    import numpy as np

    from sorta.landmarks import CachingFeatureClassifier

    for bad in ([], [np.array([])], [np.array([np.nan])]):
        model = CachingFeatureClassifier(lambda paths: bad, lambda x, y: np.zeros((1, 1)))
        with pytest.raises(ValueError):
            model(["input"], ["label"])
        assert model.features(["input"]) == [None]


def test_wrong_dimensions_do_not_rank():
    import numpy as np

    from sorta import db, search

    conn = db.connect(":memory:")
    try:
        with pytest.raises(search.EmbeddingsMissing):
            search._rank(conn, {1: np.ones(2)}, np.ones(3), "test", limit=1, offset=0, table="clip_embeddings")
    finally:
        conn.close()


def test_no_gpu_probe_for_environment(monkeypatch):
    from sorta.ui import process

    def unexpected():
        raise AssertionError

    monkeypatch.setattr(process, "nvidia_gpu_present", unexpected)
    process._gpu_present_cache_clear()
    assert "gpu_present" in process._env_payload()


def test_rollback_stale_pointer(tmp_path):
    from sorta import profiles

    ptr = tmp_path / "active.pth"
    ptr.write_bytes(b"lib\n")
    (tmp_path / "lib").mkdir()
    (tmp_path / "profile-other").mkdir()
    profiles.activate(ptr, ptr.read_bytes(), tmp_path / "profile-other")
    with pytest.raises(RuntimeError):
        profiles.rollback(ptr, b"lib\n")
    profiles.rollback(ptr, ptr.read_bytes())
    assert ptr.read_bytes() == b"lib\n"


def test_profile_prepare_refused_and_cancelled(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from sorta import profiles

    if sys.platform != "win32":
        pytest.skip("Windows profile")
    base = tmp_path / "lib"
    base.mkdir()
    python = tmp_path / "python.exe"
    pointer = tmp_path / "Lib/site-packages/_sorta_lib.pth"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_bytes(b"../../lib\n")
    args = ["uv", "--python", str(python), "--target", str(base), "--reinstall"]
    monkeypatch.setattr(profiles.launch, "run", lambda *a, **k: SimpleNamespace(returncode=1))
    assert profiles.staged(args) == 1
    assert not list(tmp_path.glob("profile-*"))
    assert pointer.read_bytes() == b"../../lib\n"
    assert profiles.staged(args, lambda: True) == 1
    assert pointer.read_bytes() == b"../../lib\n"


def test_cpu_is_a_single_run_override():
    from sorta.ui.process import _validate_process_payload

    cfg = {"source_dir": "sample"}
    assert _validate_process_payload(dict(cfg, cpu_once=True))[1].cpu_once
    assert not _validate_process_payload(cfg)[1].cpu_once
    assert _validate_process_payload(dict(cfg, cpu_once="true")) is None


def test_model_reuse_is_scoped(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(accel, "managed", True)
    monkeypatch.setattr(accel, "_clip", {})
    lib = Mock()
    for weights in ("a", "a", "b"):
        accel.clip_bundle(lib, "test", weights, "cpu")
    assert lib.create_model_and_transforms.call_count == 2
    accel.clip_bundle(lib, "test", "b", "cuda")
    assert lib.create_model_and_transforms.call_count == 3


def test_idle_worker_restarts(tmp_path, monkeypatch):
    monkeypatch.setenv("SORTA_DEVICE", "cpu")
    with recovery.processing(tmp_path / "index") as worker:
        worker.idle_seconds = 0.1
        fn = worker.build(unstable, tmp_path / "marker")
        timer = worker.timer
        timer.join(waiting.timeout_s())
        assert worker.process is None
        assert fn(4) == 4


def test_exception_releases_database(tmp_path, monkeypatch):
    from sorta import db

    path = tmp_path / "index"
    with monkeypatch.context() as m:
        with pytest.raises(RuntimeError):
            m.setattr(db, "_migrate", lambda conn: (_ for _ in ()).throw(RuntimeError()))
            db.connect(path)
    renamed = path.rename(tmp_path / "reopened")
    db.connect(renamed).close()
    renamed.unlink()


def test_worker_deadline_is_bounded(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setenv("SORTA_DEVICE", "gpu")
    worker = recovery.Worker()
    ticks = iter([0, 1000, 2000, 3000])

    def start():
        worker.pipe = Mock()
        worker.pipe.poll.return_value = False
        worker.process = Mock()

    monkeypatch.setattr(worker, "_start", start)
    monkeypatch.setattr(recovery, "time", Mock(monotonic=lambda: next(ticks)))
    with pytest.raises(recovery.Interrupted):
        worker.call((0, "", "", (), "infer", ()))
    assert worker.restarted and worker.stopped and worker.process is None
