"""The real HTTP exporter stays asynchronous, guarded and selection-bound."""
import json
import threading
import time
import urllib.parse
import unittest
import sys
from unittest.mock import patch

from sorta.exchange import ExchangeError
from tests import waiting
from tests.test_ui import UiServerTestBase


@unittest.skipUnless(sys.platform == "win32", "Windows reference export workflow")
class TestExchangeRoutes(UiServerTestBase):
    def prepare(self):
        a, _, _ = self.add_photo_file("Synthetic GPS.jpg")
        b, _, _ = self.add_photo_file("Synthetic noGPS.jpg")
        cid = self.conn.execute("INSERT INTO face_clusters(label) VALUES('Synthetic Person')").lastrowid
        for fid in (a, b):
            self.conn.execute("INSERT INTO faces(file_id,bbox,embedding,cluster_id) VALUES(?,'[0,0,1,1]',X'',?)", (fid, cid))
        self.conn.commit()
        self.start_server()
        answer = waiting.fetch(self.base_url + "/api/search?q=" + urllib.parse.quote("Synthetic Person"))
        assert answer.status == 200
        items = answer.json()["items"]
        return [{"row_id": str(x["file_id"]), "token": x["exchange_token"]} for x in items]

    def done(self):
        end = time.monotonic() + waiting.timeout_s()
        while time.monotonic() < end:
            data = waiting.fetch(self.base_url + "/api/exchange/status").json()
            if not data["running"]:
                return data
            time.sleep(.01)
        self.fail("Synthetic export did not finish")

    def test_real_selected_export_and_newer_revision(self):
        picked = self.prepare()
        output = self.root / "synthetic.zip"
        response = waiting.post_json(self.base_url + "/api/exchange/export", {"selected": picked, "output": str(output), "title": "Synthetic", "collection_id": None})
        self.assertEqual(response.status, 200)
        first = self.done()
        self.assertEqual(first["phase"], "completed")
        self.assertEqual(first["result"]["record_count"], 2)
        response = waiting.post_json(self.base_url + "/api/exchange/export", {"selected": picked[1:], "output": str(output), "title": "Synthetic", "collection_id": first["result"]["collection_id"]})
        self.assertEqual(response.status, 200)
        updated = self.done()["result"]
        self.assertEqual(updated["revision"], 2)
        self.assertEqual(updated["record_count"], 1)
        listing = waiting.fetch(self.base_url + "/api/exchange/collections").json()
        self.assertEqual(len(listing["collections"]), 1)
        self.assertEqual(listing["collections"][0]["last_output"], str(output))

    def test_stale_card_token_refuses_without_partial_file(self):
        picked = self.prepare()
        self.conn.execute("UPDATE files SET indexed_at='changed' WHERE id=?", (int(picked[0]["row_id"]),))
        self.conn.commit()
        output = self.root / "synthetic.zip"
        response = waiting.post_json(self.base_url + "/api/exchange/export", {"selected": picked, "output": str(output), "title": "Synthetic"})
        self.assertEqual(response.status, 200)
        self.assertEqual(self.done()["code"], "REFUSE_STALE")
        self.assertFalse(output.exists())

    def test_person_bulk_selection_fetches_tokens_beyond_the_visible_page(self):
        self.prepare()
        cluster = self.conn.execute("SELECT id FROM face_clusters WHERE label='Synthetic Person'").fetchone()[0]
        for index in range(305):
            file_id, _, _ = self.add_photo_file(f"Synthetic {index:03}.jpg")
            self.conn.execute("INSERT INTO faces(file_id,bbox,embedding,cluster_id) VALUES(?,'[0,0,1,1]',X'',?)",
                              (file_id, cluster))
        self.conn.commit()
        url = self.base_url + "/api/search?q=" + urllib.parse.quote("Synthetic Person")
        first = waiting.fetch(url + "&limit=10").json()
        bulk = waiting.fetch(url + "&exchange_selection=1").json()["rows"]
        self.assertEqual(len(first["items"]), 10)
        self.assertEqual(len(bulk), 307)
        self.assertEqual(len({row["row_id"] for row in bulk}), 307)
        self.assertTrue(all(row["token"] for row in bulk))
        self.assertEqual(bulk[0]["token"], first["items"][0]["exchange_token"])

    def test_cancel_and_other_mutations_refused_while_hashing(self):
        picked = self.prepare()
        entered = threading.Event()
        def held(*args, **kwargs):
            entered.set()
            kwargs["cancel"].wait(waiting.timeout_s())
            raise ExchangeError("Cancelled synthetic operation", "CANCELLED")
        with patch("sorta.ui.exchange.export_selection", held):
            response = waiting.post_json(self.base_url + "/api/exchange/export", {"selected": picked, "output": str(self.root / "synthetic.zip"), "title": "Synthetic"})
            self.assertEqual(response.status, 200)
            self.assertTrue(waiting.wait_for(entered))
            refusal = waiting.post_json(self.base_url + "/api/process/reset", {})
            self.assertEqual(refusal.status, 409)
            cancelled = waiting.post_json(self.base_url + "/api/exchange/cancel", {"job_id": response.json()["job_id"]})
            self.assertEqual(cancelled.status, 200)
            self.assertEqual(self.done()["phase"], "cancelled")

    def test_cross_origin_export_refuses_before_body(self):
        import urllib.request
        self.prepare()
        request = urllib.request.Request(self.base_url + "/api/exchange/export", data=json.dumps({}).encode(), headers={"Content-Type": "application/json", "Origin": "https://synthetic.invalid"})
        self.assertEqual(waiting.fetch(request).status, 403)
