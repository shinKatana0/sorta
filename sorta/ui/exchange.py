"""Background export jobs for the existing local UI."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import closing
from uuid import uuid4
from pathlib import Path
from typing import Any

from ..exchange import ExchangeError, export_selection
from ..portable_cache import PortablePreviewCache


class ExchangeJobs:
    def __init__(self, db_path: Path, cfg: Any) -> None:
        self.db_path, self.cfg = db_path, cfg
        self.lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.state: dict = {"running": False, "phase": "idle", "completed": 0, "total": 0}

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.state)

    def storage(self, output: str, *, clear: bool = False) -> dict:
        import shutil
        from ..portable_cache import DEFAULT_BYTES

        result: dict = {"cache": {"bytes": 0, "disk_bytes": 0, "entries": 0, "limit": DEFAULT_BYTES}}
        try:
            result["available"] = shutil.disk_usage(Path(output).parent if output else self.db_path.parent).free
        except OSError:
            pass
        if PortablePreviewCache.location(self.db_path).is_file():
            try:
                with closing(PortablePreviewCache(self.db_path)) as cache:
                    if clear:
                        cache.clear()
                    result["cache"] = cache.usage()
            except (OSError, sqlite3.Error):
                result["cache_error"] = True
        return result

    def start(self, body: object) -> str:
        if not isinstance(body, dict) or not isinstance(body.get("selected"), list) or not isinstance(body.get("output"), str) or not isinstance(body.get("title"), str):
            raise ExchangeError("invalid export body", "REFUSE_SELECTION")
        if body.get("collection_id") is not None and not isinstance(body["collection_id"], str):
            raise ExchangeError("E_COLLECTION", "E_COLLECTION")
        if not isinstance(body.get("profile", "references"), str) or not isinstance(body.get("quality", "balanced"), str):
            raise ExchangeError("E_PROFILE", "E_PROFILE")
        with self.lock:
            if self.state["running"]:
                raise ExchangeError("E_BUSY", "E_BUSY")
            job_id = str(uuid4())
            self.cancel_event = threading.Event()
            self.state = {"running": True, "phase": "capturing", "completed": 0, "total": len(body["selected"]), "job_id": job_id}
        threading.Thread(target=self._run, args=(dict(body),), daemon=True).start()
        return job_id

    def _run(self, body: dict) -> None:
        def progress(update: dict) -> None:
            with self.lock:
                self.state.update(update)
        try:
            result = export_selection(self.db_path, body["selected"], body["output"], body["title"],
                                      body.get("collection_id"), cfg=self.cfg,
                                      profile=body.get("profile", "references"), quality=body.get("quality", "balanced"),
                                      cancel=self.cancel_event, progress=progress)
            progress({"phase": "completed", "result": result, "code": None})
        except ExchangeError as exc:
            progress({"phase": "cancelled" if exc.code == "CANCELLED" else "failure", "code": exc.code, "message": str(exc)})
        except (OSError, ValueError) as exc:
            progress({"phase": "failure", "code": "E_OUTPUT", "message": str(exc)})
        except sqlite3.Error as exc:
            progress({"phase": "failure", "code": "E_STATE", "message": str(exc)})
        finally:
            progress({"running": False})

    def cancel(self, job_id: str | None = None) -> bool:
        with self.lock:
            if job_id is not None and self.state.get("job_id") != job_id:
                return False
            self.cancel_event.set()
            return True
