"""Keep both installer metadata and distribution ordering monotonic."""
from pathlib import Path

from packaging.version import Version


def test_stable_order_and_upgrade_cleanup():
    script = (Path(__file__).parents[1] / "packaging/windows/sorta.iss").read_text("utf8")
    assert Version("0.7.0") < Version("0.7.1rc1") < Version("0.7.1")
    previous = (0, 7, 0, 0)
    for name in ("0.7.1rc1", "0.7.1"):
        block = script.split(f'Version == "{name}"', 1)[1].split("#", 1)[0]
        number = block.split("VersionInfoVersion=")[1].splitlines()[0]
        assert f"VersionInfoProductVersion={number}" in block
        current = tuple(map(int, number.split(".")))
        assert current > previous
        previous = current
    cleanup = script.split("[InstallDelete]")[1].split("[Files]")[0]
    for name in ("0.7.0", "0.7.1rc1"):
        assert f"sorta-{name}.dist-info" in cleanup
