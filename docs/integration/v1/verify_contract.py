"""Focused adversarial checks, independent of generated expected package outcomes."""
import copy
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import check
from generate import MAX_INT, encoded, package, png, record, sha, zip_bytes


class ContractTests(unittest.TestCase):
    def setUp(self):
        parent = check.ROOT.parents[2] / ".local/exchange-v1-tests"
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "synthetic.zip"

    def validate(self, pair):
        self.path.write_bytes(zip_bytes(*pair))
        return check.package(self.path)

    def test_missing_is_not_null(self):
        schema = check.parse((check.ROOT / "schema/media.schema.json").read_bytes())
        r = record("r", png(255))
        self.assertTrue(check.schema_valid(schema, r))
        del r["original_gps"]
        self.assertFalse(check.schema_valid(schema, r))

    def test_integer_is_not_boolean_or_fraction(self):
        schema = {"type": "integer", "maximum": MAX_INT}
        for value in (True, 1.0, MAX_INT + 1):
            self.assertFalse(check.schema_valid(schema, value))
        self.assertTrue(check.schema_valid(schema, MAX_INT))

    def test_duplicate_json_keys_refuse(self):
        with self.assertRaisesRegex(check.Invalid, "E_JSON"):
            check.parse(b'{"a":1,"a":2}')

    def test_nonfinite_refuses(self):
        for value in (b'{"a":NaN}', b'{"a":1e999}'):
            with self.assertRaisesRegex(check.Invalid, "E_JSON"):
                check.parse(value)

    def test_invalid_unicode_refuses(self):
        for value in (b'"\\ud800"', b'"\\n"', b'"\xff"'):
            with self.assertRaisesRegex(check.Invalid, "E_JSON"):
                check.parse(value)

    def test_excessive_nesting_refuses(self):
        with self.assertRaisesRegex(check.Invalid, "E_LIMIT"):
            check.parse(("[" * 34 + "0" + "]" * 34).encode())

    def test_same_bytes_are_distinct_records(self):
        data = png(255)
        a, b = record("A", data), record("a", data)
        b["original"]["locator"] = copy.deepcopy(a["original"]["locator"])
        head = self.validate(package([a, b]))
        self.assertEqual(["A", "a"], head["members"])

    def test_capture_does_not_gain_timezone_or_negative_analysis(self):
        r = record("r", png(255))
        self.validate(package([r]))
        self.assertIsNone(r["capture"]["value"])
        self.assertIsNone(r["capture"]["utc_offset_minutes"])
        self.assertEqual([], r["classifications"])

    def test_impossible_calendar_date_refuses(self):
        r = record("r", png(255))
        r["capture"].update(value="2026-02-30", precision="date", source="manual")
        with self.assertRaisesRegex(check.Invalid, "E_METADATA"):
            self.validate(package([r]))

    def test_metadata_extension_still_bounded(self):
        r = record("r", png(255))
        r["extensions"] = {"synthetic.long": "x" * 4097}
        with self.assertRaisesRegex(check.Invalid, "E_LIMIT"):
            self.validate(package([r]))

    def test_original_device_and_parent_paths_refuse(self):
        for path in ("C:\\CON.png", "C:\\a\\..\\b.png", "C:\\a.\\b.png", "..\\b.png"):
            r = record("r", png(255))
            r["original"]["locator"]["value"] = path
            with self.assertRaisesRegex(check.Invalid, "E_LOCATOR"):
                self.validate(package([r]))

    def test_current_availability_is_not_export_claim(self):
        original, replaced = png(255), png(128)
        self.assertEqual(len(original), len(replaced))
        self.assertEqual("UNAVAILABLE", check.original_decision(sha(original), None))
        self.assertEqual("CONTENT_MISMATCH", check.original_decision(sha(original), replaced))

    def test_preview_digest_is_independent(self):
        with zipfile.ZipFile(check.ROOT / "corpus/packages/previews.zip") as z:
            m = json.loads(z.read("manifest.json"))
            members = {n: z.read(n) for n in z.namelist() if n != "manifest.json"}
        r = json.loads(members["media.jsonl"])
        r["preview"]["sha256"] = "0" * 64
        members["media.jsonl"] = encoded(r)
        for item in m["inventory"]:
            item.update(bytes=len(members[item["path"]]), sha256=sha(members[item["path"]]))
        with self.assertRaisesRegex(check.Invalid, "E_INTEGRITY"):
            self.validate((m, members))

    def test_zip_repacking_does_not_change_identity(self):
        pair = package([record("r", png(255))])
        first = self.validate(pair)
        with zipfile.ZipFile(self.path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("media.jsonl", pair[1]["media.jsonl"])
            z.writestr("manifest.json", encoded(pair[0]))
        self.assertEqual(first, check.package(self.path))

    def test_reformatted_manifest_conflicts(self):
        pair = package([record("r", png(255))])
        first = self.validate(pair)
        with zipfile.ZipFile(self.path, "w") as z:
            z.writestr("media.jsonl", pair[1]["media.jsonl"])
            z.writestr("manifest.json", json.dumps(pair[0], indent=2).encode())
        second = check.package(self.path)
        self.assertEqual("REJECT_SNAPSHOT_CONFLICT", check.update([first], second))

    def test_historical_snapshot_is_not_rebound(self):
        heads = check.parse((check.ROOT / "corpus/heads.json").read_bytes())
        self.assertEqual("REJECT_SNAPSHOT_CONFLICT", check.update([heads["update"]], heads["same-snapshot-new-revision"], [heads["references"]]))

    def test_selection_ignores_new_ranking(self):
        vectors = check.parse((check.ROOT / "corpus/selection-cases.json").read_bytes())
        c = next(x for x in vectors if x["name"] == "query-ranking-changed")
        self.assertEqual(("READY", ["1", "2"]), check.selection(c))

    def test_imported_identity_does_not_collapse_to_path(self):
        heads = check.parse((check.ROOT / "corpus/heads.json").read_bytes())
        keys = {(h["collection_id"], h["snapshot_id"], "r1") for h in [heads["references"], heads["other-collection"]]}
        self.assertEqual(2, len(keys))


if __name__ == "__main__":
    unittest.main()
