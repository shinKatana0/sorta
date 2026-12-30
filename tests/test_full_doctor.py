import threading
from types import SimpleNamespace

import pytest

from sorta import accel, doctor
from tests import waiting


def test_private_values_do_not_reach_support(tmp_path):
    payload = {"torch": {"error": "secret", "gps": [1, 2]}, "models": ["failed"],
               "runtime": "/user/private", "serial": "abc", "geo": "available"}
    assert doctor.report(payload) == {"geo": "available"}
    (tmp_path / "result").write_bytes(b"bad")
    assert doctor.read_result(tmp_path) == {}


def test_running_is_idempotent_and_shutdown_cancels(monkeypatch):
    job = doctor.Job()
    entered = threading.Event()

    def hold(full):
        entered.set()
        assert job.stop.wait(waiting.timeout_s())
        return "cancelled"

    monkeypatch.setattr(job, "_child", hold)
    job.start()
    assert entered.wait(waiting.timeout_s())
    job.start()
    assert job.snapshot()["job"] == 1
    assert job.snapshot()["state"] == "running"
    job.close()
    assert job.snapshot()["state"] == "cancelled"
    assert not job.thread.is_alive()


def test_explicit_intent(monkeypatch):
    monkeypatch.setenv("SORTA_DEVICE", "gpu")
    with pytest.raises(RuntimeError):
        accel.torch_device(SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    with pytest.raises(RuntimeError):
        accel.onnx_providers(object())
    with pytest.raises(RuntimeError):
        accel.validate_faces(SimpleNamespace(models={"det": None}))
    monkeypatch.setenv("SORTA_DEVICE", "cpu")
    assert accel.torch_device(object()) == "cpu"
    assert accel.onnx_providers(object()) == ["CPUExecutionProvider"]

def test_activation_and_restore(tmp_path):
    from sorta.profiles import activate

    pointer = tmp_path / "lib.pth"
    pointer.write_bytes(b"lib\n")
    activate(pointer, b"lib\n", tmp_path / "new")
    assert pointer.read_bytes() == b"new\n"
    with pytest.raises(RuntimeError):
        activate(pointer, b"lib\n", tmp_path / "late")
    assert pointer.read_bytes() == b"new\n"
    activate(pointer, b"new\n", tmp_path / "lib")
    assert pointer.read_bytes() == b"lib\n"


def test_live_server_during_check(monkeypatch, tmp_path):
    import json
    from urllib.request import Request, urlopen

    from sorta import db, ui
    from sorta.config import Config

    entered = threading.Event()
    job = doctor.Job()
    monkeypatch.setattr(doctor, "job", job)

    def wait(full):
        entered.set()
        job.stop.wait(waiting.timeout_s())
        return "cancelled"

    monkeypatch.setattr(job, "_child", wait)
    cfg = Config(sources=[tmp_path], database=tmp_path / "test.db", raw={})
    conn = db.connect(cfg.database)
    server = ui.build_server(cfg, conn, port=0)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def post(action):
        req = Request(base + "/api/doctor/" + action, b"{}",
                      headers={"Content-Type": "application/json", "Origin": base})
        with urlopen(req, timeout=waiting.timeout_s()) as response:
            return json.load(response)

    try:
        assert post("start")["job"] == 1
        assert entered.wait(waiting.timeout_s())
        assert post("start")["job"] == 1
        for path in ("/", "/api/startup", "/api/settings", "/api/doctor"):
            with urlopen(base + path, timeout=waiting.timeout_s()) as response:
                assert response.status == 200
        assert job.snapshot()["state"] == "running"
        post("cancel")
        job.thread.join(waiting.timeout_s())
        assert job.snapshot()["state"] == "cancelled"
    finally:
        job.close()
        server.shutdown()
        thread.join(waiting.timeout_s())
        server.server_close()
        conn.close()

@pytest.mark.parametrize("gb,cap", [(6, 8), (8, 16), (12, 32), (16, 64)])
def test_bounded_inference(gb, cap):
    assert accel.batch_limit(gb * 1024**3) == cap
    calls = []

    def encode(ids):
        calls.append(len(ids))
        if len(ids) > 2:
            raise MemoryError
        return ids

    assert accel.bounded_batches([1, 2, 3, 4], cap, encode, MemoryError) == [[1, 2], [3, 4]]
    assert calls == [4, 2, 2]
    with pytest.raises(MemoryError):
        accel.bounded_batches(list(range(8)), cap, encode, MemoryError)
    assert calls[-2:] == [8, 4]

@pytest.mark.parametrize("program,expected", [
    ("raise SystemExit(4)", "failed"),
    ("from pathlib import Path; Path('result').write_bytes(b'bad')", "failed"),
    ("import threading; threading.Event().wait(30)", "timeout"),
])
def test_child_outcomes(monkeypatch, program, expected):
    import time

    from sorta import launch

    popen = launch.popen
    children = []

    def replace(cmd, **kwargs):
        cmd[2] = "import sys; sys.stdin.buffer.read(1); " + program
        child = popen(cmd, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(launch, "popen", replace)
    job = doctor.Job()
    job.started = time.monotonic() - (301 if expected == "timeout" else 0)
    assert job._child(False) == expected
    assert children and children[0].poll() is not None


def test_private_local_data_never_in_report():
    job = doctor.Job()
    job.local = {"username": "PRIVATE", "path": "PRIVATE", "features": ["PRIVATE"]}
    job.last = {"label": {"gps": "PRIVATE"}}
    job.results = {"geo": "available", "torch": "PRIVATE"}
    assert job.snapshot()["checks"] == {"geo": "available"}


def test_missing_optional_import(monkeypatch, tmp_path):
    import builtins
    import json

    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name in {"torch", "onnxruntime", "onnx"}:
            raise ImportError("PRIVATE")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    doctor.probe(tmp_path, True)
    checks = json.loads((tmp_path / "result").read_bytes())
    assert checks["torch"] == checks["onnx"] == "missing"
    assert "PRIVATE" not in repr(checks)


def test_quick_probe_contract(tmp_path):
    doctor.probe(tmp_path, False)
    checks = doctor.read_result(tmp_path)
    assert set(checks) == set(doctor.BASIC_KEYS)
    assert "exiftool" in checks and "vlm" not in checks
    assert doctor.Job().snapshot()["total"] == len(doctor.KEYS)
