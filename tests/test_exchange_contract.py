"""Exercise the complete sealed exchange suite in an isolated interpreter."""
import importlib
import runpy
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace


def _run_contract():
    contract = Path(__file__).resolve().parents[1] / "docs/integration/v1"
    sys.path.insert(0, str(contract))
    generator = importlib.import_module("generate")

    # The oversized manifest was sealed with a DOS ZIP creator byte. Python
    # defaults to Unix on POSIX. Set only the generator's default, leaving
    # explicit creator fields, the reader and every byte comparison intact.
    class FixtureInfo(zipfile.ZipInfo):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.create_system = 0

    generator.zipfile = SimpleNamespace(
        ZipInfo=FixtureInfo, ZipFile=zipfile.ZipFile, ZIP_STORED=zipfile.ZIP_STORED,
    )
    runpy.run_path(str(contract / "run.py"), run_name="__main__")


def test_pinned_exchange_v1_contract():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve())],
        cwd=root, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    _run_contract()
