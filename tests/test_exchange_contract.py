"""Check the pinned exchange corpus without an application exporter or sibling repo."""
import subprocess
import sys
from pathlib import Path


def test_pinned_exchange_v1_contract():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "docs/integration/v1/run.py")],
        cwd=root, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
