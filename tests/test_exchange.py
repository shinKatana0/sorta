"""Synthetic production-export identity, publication and interruption boundaries."""
import errno
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from tests.waiting import timeout_s
from sorta.db import connect, reset_index
from sorta.exchange import ExchangeError, export_selection, tokens_for

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows reference locators require drive-letter originals")


@pytest.fixture
def archive(tmp_path):
    db = tmp_path / "synthetic.sqlite3"
    conn = connect(db)
    for i in range(1, 4):
        path = tmp_path / f"Synthetic {i}.png"
        path.write_bytes(b"synthetic identical bytes")
        conn.execute("INSERT INTO files(id,path,size,mtime,ext,media_type,hash,hash_algo,indexed_at) VALUES(?,?,?,?,?,?,?,?,?)",
                     (i, str(path), path.stat().st_size, path.stat().st_mtime, "png", "photo", hashlib.sha256(path.read_bytes()).hexdigest(), "sha256", "2026-01-01T00:00:00+00:00"))
    conn.commit()
    yield db, conn, tmp_path / "selection.zip"
    conn.close()


def selection(conn, ids=(1, 2)):
    tokens = tokens_for(conn, list(ids))
    return [{"row_id": str(i), "token": tokens[i]} for i in ids]


def contents(path):
    with zipfile.ZipFile(path) as z:
        raw = z.read("manifest.json")
        return json.loads(raw), [json.loads(line) for line in z.read("media.jsonl").splitlines()], hashlib.sha256(raw).hexdigest()


def test_exact_order_duplicate_content_and_hash(archive):
    db, conn, output = archive
    result = export_selection(db, selection(conn, (2, 1)), output, "Synthetic collection")
    manifest, rows, digest = contents(output)
    assert [r["record_id"] for r in rows] == ["r2", "r1"]
    assert rows[0]["original"]["content"]["sha256"] == rows[1]["original"]["content"]["sha256"]
    assert result["content_id"] == digest
    assert manifest["record_count"] == 2
    assert all(r["capture"]["value"] is None and r["capture"]["utc_offset_minutes"] is None for r in rows)


def test_missing_original_is_not_dropped(archive):
    db, conn, output = archive
    Path(conn.execute("SELECT path FROM files WHERE id=2").fetchone()[0]).unlink()
    export_selection(db, selection(conn), output, "Synthetic")
    rows = contents(output)[1]
    assert len(rows) == 2
    assert rows[1]["original"]["availability"] == "unavailable"
    assert rows[1]["original"]["native_digest"]["algorithm"] == "sha256"
    assert rows[1]["original"]["content"] is None


def test_portable_export_private_bytes_and_profile_scoped_updates(archive):
    db, conn, output = archive
    original = Path(conn.execute("SELECT path FROM files WHERE id=1").fetchone()[0])
    missing = Path(conn.execute("SELECT path FROM files WHERE id=2").fetchone()[0])
    missing.unlink()
    exif = Image.Exif()
    exif[274], exif[270] = 6, "private embedded comment"
    Image.new("RGB", (2200, 1200), "#22bb22").save(original, format="JPEG", exif=exif)
    info = original.stat()
    conn.execute("UPDATE files SET size=?,mtime=?,hash=? WHERE id=1",
                 (info.st_size, info.st_mtime, hashlib.sha256(original.read_bytes()).hexdigest()))
    conn.commit()
    result = export_selection(db, selection(conn), output, "Synthetic", profile="previews", quality="high")
    assert result["preview_count"] == result["preview_missing"] == 1
    manifest, rows, digest = contents(output)
    assert digest == result["content_id"] and manifest["required_capabilities"] == ["previews"]
    assert rows[0]["original"]["locator"] is rows[0]["original"]["content"] is None
    assert rows[0]["original"]["availability"] == "unknown"
    assert rows[1]["original"]["availability"] == "unavailable" and rows[1]["preview"] is None
    with zipfile.ZipFile(output) as package:
        payload = package.read("previews/r1.jpg")
    assert rows[0]["preview"]["sha256"] == hashlib.sha256(payload).hexdigest()
    with Image.open(io.BytesIO(payload)) as preview:
        assert preview.height == 2048 and preview.height > preview.width
        assert not preview.getexif() and not ({"icc_profile", "xmp", "comment"} & preview.info.keys())
    helper = Path(__file__).resolve().parents[1] / "docs/integration/v1/check.py"
    subprocess.run([sys.executable, str(helper), "--package", str(output)], check=True)
    with pytest.raises(ExchangeError) as error:
        export_selection(db, selection(conn), output, "Synthetic", result["collection_id"])
    assert error.value.code == "E_PROFILE"
    changed = export_selection(db, selection(conn, (1,)), output, "Synthetic", result["collection_id"],
                               profile="previews", quality="compact")
    assert changed["revision"] == 2
    assert contents(output)[1][0]["preview"]["height"] == 1024


def test_large_export_reuses_verified_previews_and_updates_same_portable_lineage(archive):
    from sorta.large_collection import HEADER_BYTES, MAGIC, PREFIX, verify_written_collection
    from sorta.portable_cache import PortablePreviewCache

    db, conn, output = archive
    source = Path(conn.execute("SELECT path FROM files WHERE id=1").fetchone()[0])
    Image.new("RGB", (1400, 800), "#348866").save(source)
    native = hashlib.sha256(source.read_bytes()).hexdigest()
    stat = source.stat()
    conn.execute("UPDATE files SET size=?,mtime=?,hash=? WHERE id=1", (stat.st_size, stat.st_mtime, native))
    conn.commit()
    v1 = export_selection(db, selection(conn, (1,)), output, "Synthetic", profile="previews")
    large = output.with_suffix(".gscollection")
    first = export_selection(db, selection(conn, (1, 2)), large, "Synthetic", v1["collection_id"], profile="large")
    assert first["revision"] == 2 and first["record_count"] == 2
    assert first["cache_hits"] == 0 and first["cache_misses"] == 2
    assert first["preview_count"] == first["preview_missing"] == 1
    with large.open("rb") as stream:
        header = stream.read(HEADER_BYTES)
        magic, body_bytes, _, count = PREFIX.unpack_from(header)
        assert magic == MAGIC and body_bytes == large.stat().st_size - len(header)
        facts = json.loads(header[PREFIX.size:PREFIX.size + count])
        stream.read(facts["entity_bytes"])
        row = json.loads(stream.read(int.from_bytes(stream.read(4), "big")))
        preview = stream.read(row["preview"]["bytes"])
        assert hashlib.sha256(preview).hexdigest() == row["preview"]["sha256"]
        assert row["original"]["locator"] is None and row["layout_decision"] is None
        assert row["extensions"]["sorta.verified_original"]["sha256"] == native
    assert verify_written_collection(large, header, lambda: None) == hashlib.sha256(large.read_bytes()).hexdigest()
    second = export_selection(db, selection(conn, (1,)), large, "Synthetic", first["collection_id"], profile="large")
    assert second["revision"] == 3 and second["cache_hits"] == 1 and second["cache_misses"] == 0
    cache = PortablePreviewCache(db)
    try:
        cache.connection.execute("UPDATE previews SET digest='damaged'")
        cache.connection.commit()
    finally:
        cache.close()
    third = export_selection(db, selection(conn, (1,)), large, "Synthetic", first["collection_id"], profile="large")
    assert third["cache_hits"] == 0 and third["cache_misses"] == 1
    before = large.read_bytes()
    cancel = threading.Event()
    with pytest.raises(ExchangeError) as error:
        export_selection(db, selection(conn, (1,)), large, "Synthetic", first["collection_id"], profile="large",
                         cancel=cancel, checkpoint=lambda phase: cancel.set() if phase == "hashed" else None)
    assert error.value.code == "CANCELLED" and large.read_bytes() == before
    assert not list(large.parent.glob("*.tmp")) and not list(large.parent.glob("*.source"))



def test_portable_missing_previews_do_not_replace_usable_package(archive):
    db, conn, output = archive
    first = export_selection(db, selection(conn), output, "References")
    bytes_before = output.read_bytes()
    with pytest.raises(ExchangeError) as error:
        export_selection(db, selection(conn), output, "No usable previews", profile="previews")
    assert error.value.code == "E_OUTPUT_EXISTS"
    absent = output.with_name("no-previews.zip")
    with pytest.raises(ExchangeError) as error:
        export_selection(db, selection(conn), absent, "No usable previews", profile="previews")
    assert error.value.code == "E_NO_PREVIEWS"
    assert not absent.exists()
    assert contents(output)[0]["collection_id"] == first["collection_id"]
    assert output.read_bytes() == bytes_before
    assert not list(output.parent.glob("*.source"))


@pytest.mark.parametrize("container_transform", [False, True])
def test_portable_heic_upright_and_metadata_removed(tmp_path, container_transform):
    import pillow_heif

    from sorta.portable_preview import render_preview

    pillow_heif.register_heif_opener()
    source = tmp_path / "oriented-source.heic"
    fixture = "synthetic-matrix.heic" if container_transform else "synthetic-exif.heic"
    source.write_bytes((Path(__file__).parent / "fixtures" / fixture).read_bytes())
    result = render_preview(source, "photo", "balanced")
    assert result is not None
    payload, width, height = result
    assert (width, height) == (360, 640)
    with Image.open(io.BytesIO(payload)) as decoded:
        assert decoded.getpixel((180, 50))[0] > 200
        assert decoded.getpixel((180, 590))[1] > 200
        assert not decoded.getexif()


@pytest.mark.parametrize("change", ["reset", "reuse", "row", "association", "person"])
def test_displayed_tokens_refuse_stale_selection(archive, change):
    db, conn, output = archive
    picked = selection(conn)
    if change == "reset":
        reset_index(conn)
    elif change == "reuse":
        row = dict(conn.execute("SELECT * FROM files WHERE id=1").fetchone())
        conn.execute("DELETE FROM files WHERE id=1")
        conn.execute("INSERT INTO files(id,path,size,mtime,ext,media_type,indexed_at) VALUES(1,?,1,0,'png','photo','synthetic')", (row["path"],))
    elif change == "row":
        conn.execute("UPDATE files SET taken_at='2026-01-01' WHERE id=1")
    elif change == "association":
        conn.execute("INSERT INTO manual_places(file_id,country,updated_at) VALUES(1,'ZZ','synthetic')")
    else:
        cluster = conn.execute("INSERT INTO face_clusters(label) VALUES('Synthetic person')").lastrowid
        conn.execute("INSERT INTO faces(file_id,bbox,embedding,cluster_id) VALUES(1,'[0,0,1,1]',X'',?)", (cluster,))
    conn.commit()
    with pytest.raises(ExchangeError, match="REFUSE_STALE"):
        export_selection(db, picked, output, "Synthetic")
    assert not output.exists()


def test_forbidden_selected_record_refuses_whole_set(archive):
    db, conn, output = archive
    conn.execute("INSERT INTO media_class(file_id,verdict,source,updated_at) VALUES(2,'document','heuristic','synthetic')")
    conn.commit()
    with pytest.raises(ExchangeError, match="REFUSE_FORBIDDEN"):
        export_selection(db, selection(conn), output, "Synthetic")
    assert not output.exists()


@pytest.mark.parametrize("selected", [[], [{"row_id": "1", "token": None}]])
def test_empty_or_stale_input_refuses(archive, selected):
    db, _, output = archive
    with pytest.raises(ExchangeError):
        export_selection(db, selected, output, "Synthetic")


def test_reset_preserves_collection_revision_even_clear_geo(archive):
    db, conn, output = archive
    first = export_selection(db, selection(conn), output, "Synthetic")
    reset_index(conn, clear_geo=True)
    assert conn.execute("SELECT last_revision FROM exchange_collections").fetchone()[0] == 1
    assert conn.execute("SELECT next_revision FROM exchange_collections").fetchone()[0] == 2
    assert contents(output)[0]["collection_id"] == first["collection_id"]


@pytest.mark.parametrize("boundary", ["reserved", "hashed", "staged", "before_publish"])
def test_cancellation_preserves_previous_output(archive, boundary):
    db, conn, output = archive
    first = export_selection(db, selection(conn), output, "Synthetic")
    old = output.read_bytes()
    cancel = threading.Event()
    def checkpoint(stage):
        if stage == boundary:
            cancel.set()
    with pytest.raises(ExchangeError, match="CANCELLED"):
        export_selection(db, selection(conn, (3,)), output, "Synthetic", first["collection_id"], cancel=cancel, checkpoint=checkpoint)
    assert output.read_bytes() == old
    assert conn.execute("SELECT last_revision FROM exchange_collections").fetchone()[0] == 1


def test_reset_race_after_staging_preserves_old_package(archive):
    db, conn, output = archive
    first = export_selection(db, selection(conn), output, "Synthetic")
    old = output.read_bytes()
    picked = selection(conn)
    def checkpoint(stage):
        if stage == "staged":
            reset_index(conn)
    with pytest.raises(ExchangeError, match="REFUSE_STALE"):
        export_selection(db, picked, output, "Synthetic", first["collection_id"], checkpoint=checkpoint)
    assert output.read_bytes() == old


def test_changed_original_after_hash_refuses(archive):
    db, conn, output = archive
    path = Path(conn.execute("SELECT path FROM files WHERE id=1").fetchone()[0])
    def checkpoint(stage):
        if stage == "staged":
            before = path.stat()
            path.write_bytes(b"replaced identical size!!")
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ExchangeError, match="REFUSE_CHANGED_CONTENT"):
        export_selection(db, selection(conn), output, "Synthetic", checkpoint=checkpoint)
    assert not output.exists()


def test_rename_failure_preserves_previous_output(archive, monkeypatch):
    db, conn, output = archive
    first = export_selection(db, selection(conn), output, "Synthetic")
    old = output.read_bytes()
    def fail(*_):
        raise OSError("synthetic rename failure")
    monkeypatch.setattr("sorta.exchange.os.replace", fail)
    with pytest.raises(OSError):
        export_selection(db, selection(conn), output, "Synthetic", first["collection_id"])
    assert output.read_bytes() == old


@pytest.mark.parametrize("boundary", ["reserved", "staged", "published"])
def test_dedicated_process_interruption_and_recovery(archive, boundary):
    db, conn, output = archive
    first = export_selection(db, selection(conn), output, "Synthetic")
    picked = selection(conn, (3,))
    request = output.with_suffix(".request.json")
    request.write_text(json.dumps(picked), encoding="utf8")
    program = """import json,os,sys
from sorta.exchange import export_selection
def checkpoint(stage):
    if stage==sys.argv[5]: os._exit(73)
export_selection(sys.argv[1],json.load(open(sys.argv[2],encoding='utf8')),sys.argv[3],'Synthetic',sys.argv[4],checkpoint=checkpoint)
"""
    result = subprocess.run([sys.executable, "-c", program, str(db), str(request), str(output), first["collection_id"], boundary], check=False)
    assert result.returncode == 73
    expected = 2 if boundary == "published" else 1
    assert contents(output)[0]["revision"] == expected
    recovered = export_selection(db, picked, output, "Synthetic", first["collection_id"])
    assert recovered["revision"] == 3
    assert conn.execute("SELECT state FROM exchange_exports WHERE revision=2").fetchone()[0] == ("Published" if boundary == "published" else "Failed")


def test_same_database_concurrent_export_refuses(archive):
    db, conn, output = archive
    picked, errors = selection(conn), []
    def checkpoint(stage):
        if stage == "staged":
            try:
                export_selection(db, picked, output, "Synthetic")
            except ExchangeError as exc:
                errors.append(exc.code)
    export_selection(db, picked, output, "Synthetic", checkpoint=checkpoint)
    assert errors == ["E_BUSY"]


def test_post_publication_failure_is_reported_as_published(archive):
    db, conn, output = archive
    def checkpoint(stage):
        if stage == "published":
            raise OSError("synthetic history commit boundary")
    result = export_selection(db, selection(conn), output, "Synthetic", checkpoint=checkpoint)
    assert result["recovery_required"] is True
    assert contents(output)[0]["snapshot_id"] == result["snapshot_id"]
    assert conn.execute("SELECT state FROM exchange_exports").fetchone()[0] == "Staged"
    next_result = export_selection(db, selection(conn), output, "Synthetic", result["collection_id"])
    assert next_result["revision"] == 2
    assert conn.execute("SELECT state FROM exchange_exports WHERE revision=1").fetchone()[0] == "Published"


def test_two_processes_cannot_publish_concurrently(archive, monkeypatch):
    db, conn, output = archive
    request = output.with_suffix(".request.json")
    request.write_text(json.dumps(selection(conn)), encoding="utf8")
    marker = output.with_suffix(".ready")
    program = """import json,sys,time
from pathlib import Path
from sorta.exchange import export_selection
def checkpoint(stage):
    if stage=='staged':
        Path(sys.argv[4]).write_text('synthetic ready')
        time.sleep(60)
export_selection(sys.argv[1],json.load(open(sys.argv[2],encoding='utf8')),sys.argv[3],'Synthetic',checkpoint=checkpoint)
"""
    child = subprocess.Popen([sys.executable, "-c", program, str(db), str(request), str(output), str(marker)])
    try:
        deadline = time.monotonic() + 30
        while not marker.exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(.02)
        assert marker.exists(), "Dedicated export child did not reach its controlled boundary"
        with pytest.raises(ExchangeError, match="E_BUSY"):
            export_selection(db, selection(conn), output, "Synthetic")
    finally:
        child.terminate()
        child.wait(timeout=timeout_s())
    if sys.platform == "win32":
        import msvcrt

        locking = msvcrt.locking

        def delayed_lock_release(_fd, mode, _size):
            assert mode == msvcrt.LK_NBLCK
            monkeypatch.setattr(msvcrt, "locking", locking)
            raise PermissionError(errno.EACCES, "Synthetic delayed Windows lock release")

        monkeypatch.setattr(msvcrt, "locking", delayed_lock_release)
    recovered = export_selection(db, selection(conn), output, "Synthetic")
    assert recovered["revision"] == 1


def test_rich_metadata_matches_unchanged_contract(archive):
    db, conn, output = archive
    conn.execute("UPDATE files SET gps_lat=0,gps_lon=0,taken_at='2026-01-02T03:04:05',taken_at_source='exif',taken_at_confidence='high' WHERE id IN (1,3)")
    conn.execute("INSERT INTO files(id,path,size,mtime,ext,media_type,indexed_at) VALUES(4,'C:/Synthetic/unselected-source.png',0,0,'png','photo','synthetic')")
    conn.execute("INSERT INTO restored_files VALUES(3,4,'synthetic_restore','2026-01-01T00:00:00Z')")
    conn.execute("INSERT INTO places(file_id,country,city,confidence,updated_at) VALUES(2,'ZZ','Synthetic City','session_inferred','synthetic')")
    conn.execute("INSERT INTO manual_places(file_id,country,region_geonameid,updated_at) VALUES(2,'ZZ',777,'2026-01-01T00:00:00Z')")
    conn.execute("INSERT INTO face_clusters(id,label) VALUES(1,'Synthetic Person')")
    conn.execute("INSERT INTO face_clusters(id,merged_into) VALUES(2,1)")
    conn.execute("INSERT INTO faces(file_id,bbox,embedding,cluster_id) VALUES(1,'[0,0,1,1]',X'',2)")
    for eid, origin in [(1, 'auto'), (2, 'manual')]:
        conn.execute("INSERT INTO events(id,started_at,ended_at,name,origin) VALUES(?,'2026-01-02T03:04:05','2026-01-02T03:04:05','Synthetic Event',?)", (eid, origin))
        conn.execute("INSERT INTO event_files VALUES(?,1)", (eid,))
    conn.commit()
    export_selection(db, selection(conn, (1, 2, 3)), output, "Synthetic metadata")
    rows = contents(output)[1]
    assert rows[0]["original_gps"]["point"] == {"latitude": 0.0, "longitude": 0.0}
    assert rows[0]["people"] == ["p1"]
    assert rows[0]["events"] == ["e1", "e2"]
    assert rows[1]["original_gps"] is None and rows[1]["inferred_places"][0]["method"] == "session"
    assert rows[1]["manual_place"]["place"]["geonames_id"] == 777
    assert rows[2]["original_gps"] is None and rows[2]["derived"]["inherited_gps"] is not None
    assert rows[2]["derived"]["source"]["row_id"] == "4"
    helper = Path(__file__).resolve().parents[1] / "docs/integration/v1/check.py"
    result = subprocess.run([sys.executable, str(helper), "--package", str(output)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_api_captures_selection_before_caller_mutates_it(archive):
    db, conn, output = archive
    picked = selection(conn, (1,))
    def checkpoint(stage):
        if stage == "reserved":
            picked[:] = selection(conn, (2,))
    export_selection(db, picked, output, "Synthetic", checkpoint=checkpoint)
    assert [r["record_id"] for r in contents(output)[1]] == ["r1"]


def test_missing_blake3_original_does_not_need_a_hash_backend(archive, monkeypatch):
    import blake3
    db, conn, output = archive
    path = Path(conn.execute("SELECT path FROM files WHERE id=1").fetchone()[0])
    digest = blake3.blake3(path.read_bytes()).hexdigest()
    conn.execute("UPDATE files SET hash=?,hash_algo='blake3' WHERE id=1", (digest,))
    conn.commit()
    picked = selection(conn, (1,))
    path.unlink()
    monkeypatch.setitem(sys.modules, "blake3", None)
    export_selection(db, picked, output, "Synthetic")
    original = contents(output)[1][0]["original"]
    assert original["availability"] == "unavailable"
    assert original["native_digest"]["value"] == digest


def test_changed_staging_package_preserves_previous_output(archive):
    db, conn, output = archive
    first = export_selection(db, selection(conn), output, "Synthetic")
    old = output.read_bytes()
    def checkpoint(stage):
        if stage == "before_publish":
            temporary = conn.execute("SELECT temporary FROM exchange_exports WHERE revision=2").fetchone()[0]
            Path(temporary).write_bytes(b"synthetic corruption")
    with pytest.raises(ExchangeError, match="Staged package changed"):
        export_selection(db, selection(conn), output, "Synthetic", first["collection_id"], checkpoint=checkpoint)
    assert output.read_bytes() == old


def test_digestless_selected_original_must_match_indexed_stat(archive):
    db, conn, output = archive
    conn.execute("UPDATE files SET hash=NULL,hash_algo=NULL WHERE id=1")
    conn.commit()
    picked = selection(conn, (1,))
    path = Path(conn.execute("SELECT path FROM files WHERE id=1").fetchone()[0])
    path.write_bytes(b"different synthetic original")
    with pytest.raises(ExchangeError, match="Original differs from indexed stat"):
        export_selection(db, picked, output, "Synthetic")
    assert not output.exists()
