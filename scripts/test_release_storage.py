"""Storage policy tests confined to temporary synthetic runs."""
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import release_storage as storage


class StorageTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        change = patch.object(storage, "BASE", self.root / "scratch")
        change.start()
        self.addCleanup(change.stop)

    def stage(self, keep=True):
        archive = self.root / "fixture.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("../outside", b"synthetic")
        with patch.object(storage, "preflight"):
            run, result = storage.verify_zip(archive, 1, keep)
        self.assertFalse((self.root / "outside").exists())
        self.assertEqual(result, "SAFE_GENERATED")
        return run

    def test_active_and_protected(self):
        run = "a" * 32
        folder = storage.BASE / run
        folder.mkdir(parents=True)
        original = folder / "rollback.zip"
        original.write_bytes(b"retain")
        self.assertEqual(storage.clean(run, True), "ACTIVE")
        (storage.BASE / (run + ".json")).write_text("{}", encoding="utf8")
        self.assertEqual(storage.clean(run, True), "PROTECTED")
        with self.assertRaises(ValueError):
            storage.clean("../other", True)
        self.assertEqual(original.read_bytes(), b"retain")

    def test_modified_and_unknown(self):
        run = self.stage()
        folder = storage.BASE / run
        part = next(folder.iterdir())
        part.write_bytes(b"changed")
        self.assertEqual(storage.clean(run, True), "UNCERTAIN")
        (folder / "unknown").touch()
        self.assertEqual(storage.clean(run, True), "UNCERTAIN")
        self.assertTrue(part.exists())

    def test_dry_run_and_idempotence(self):
        run = self.stage()
        self.assertEqual(storage.clean(run), "SAFE_GENERATED")
        self.assertTrue((storage.BASE / run).is_dir())
        self.assertEqual(storage.clean(run, True), "SAFE_GENERATED")
        self.assertEqual(storage.clean(run, True), "ABSENT")
        self.assertEqual(storage.clean(self.stage(False)), "ABSENT")

    def test_low_space(self):
        with self.assertRaises(ValueError):
            storage.preflight(10**12)


if __name__ == "__main__":
    unittest.main()
