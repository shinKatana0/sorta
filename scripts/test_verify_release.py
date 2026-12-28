"""Exercise the offline upload gate without external services."""
import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path

from verify_release import verify


class ReleaseTest(unittest.TestCase):
    def test_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            folder = root / "assets"
            folder.mkdir()
            asset = folder / "app.zip"
            manifest = root / "sums"
            for name in ("app.exe", "bin/testhost.dll", "../unsafe", "install.log"):
                with zipfile.ZipFile(asset, "w") as archive:
                    archive.writestr(name, b"fixture")
                digest = hashlib.sha256(asset.read_bytes()).hexdigest()
                manifest.write_text(digest + "  app.zip", encoding="utf-8")
                if name == "app.exe":
                    verify(folder, manifest)
                else:
                    with self.assertRaises(ValueError):
                        verify(folder, manifest)
                asset.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    verify(folder, manifest)
                asset.unlink()
                with self.assertRaises(ValueError):
                    verify(folder, manifest)


if __name__ == "__main__":
    unittest.main()
