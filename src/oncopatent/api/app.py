"""FastAPI backend for the OncoPatent Signal web app (live mode).

    python -m uvicorn oncopatent.api.app:app --port 8000
    ONCO__PROJECT__DATASET=fixture python -m uvicorn oncopatent.api.app:app   # fixture data

Reads the DuckDB built by the export stage (``cfg.paths.duckdb``) read-only. Responses have
exactly the same shape as the static JSON export, so the frontend can switch between
``NEXT_PUBLIC_DATA_MODE=api`` and ``static`` without code changes.
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from oncopatent.config import Config, load_config
from oncopatent.export.store import Store

log = logging.getLogger("oncopatent.api")

# localhost dev servers on any port; extra origins via ONCO_API_CORS_ORIGINS (comma-separated)
LOCAL_ORIGIN_RE = r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?"


class StoreHolder:
    """Lazily opens the DuckDB so the app can start (and report a clear 503) before an export exists."""

    def __init__(self, db_path: Path, in_memory: bool = True):
        self.db_path = db_path
        # copy into memory so `oncopatent run export` can replace the file while the API runs
        self.in_memory = in_memory
        self._store: Store | None = None
        self._mtime: float | None = None
        self._lock = threading.Lock()

    def get(self) -> Store:
        with self._lock:
            if not self.db_path.exists():
                raise HTTPException(503, f"database {self.db_path} not found - run `python -m oncopatent run export` first")
            mtime = self.db_path.stat().st_mtime
            if self._store is None or mtime != self._mtime:  # pick up a fresh export automatically
                if self._store is not None:
                    self._store.close()
                self._store = Store.open(self.db_path, read_only=True, in_memory=self.in_memory)
                self._mtime = mtime
                log.info("opened %s (dataset=%s)", self.db_path, self._store.dataset)
            return self._store

    def close(self) -> None:
        with self._lock:
            if self._store is not None:
                self._store.close()
                self._store = None


def get_store(request: Request) -> Store:
    return request.app.state.holder.get()


# module-level so the string annotations (from __future__) resolve
S = Annotated[Store, Depends(get_store)]


def _csv(v: str | None) -> list[str] | None:
    if not v:
        return None
    items = [x.strip() for x in v.split(",") if x.strip()]
    return items or None


def create_app(cfg: Config | None = None, db_path: str | Path | None = None) -> FastAPI:
    cfg = cfg or load_config()
    db = Path(db_path or os.environ.get("ONCO_API_DUCKDB") or cfg.paths.duckdb)
    holder = StoreHolder(db, in_memory=os.environ.get("ONCO_API_IN_MEMORY", "1") != "0")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        holder.close()

    app = FastAPI(
        lifespan=lifespan,
        title="OncoPatent Signal API",
        version="0.1.0",
        description="Oncology patent landscape, development-likelihood scores and linked development signals. "
        + str(cfg.get("web.disclaimer", "")),
    )
    extra = _csv(os.environ.get("ONCO_API_CORS_ORIGINS")) or []
    app.add_middleware(CORSMiddleware, allow_origin_regex=LOCAL_ORIGIN_RE, allow_origins=extra,
                       allow_methods=["GET"], allow_headers=["*"])
    app.add_middleware(GZipMiddleware, minimum_size=2048)
    app.state.holder = holder
    app.state.cfg = cfg

    @app.get("/api/health")
    def health():
        ok = holder.db_path.exists()
        return {"ok": ok, "dataset": cfg.dataset, "database": str(holder.db_path)}

    @app.get("/api/meta")
    def meta(s: S):
        m = s.meta()
        m["mode"] = "api"
        return m

    @app.get("/api/points")
    def points(
        s: S,
        year_min: int | None = Query(None, description="minimum priority year (inclusive)"),
        year_max: int | None = Query(None, description="maximum priority year (inclusive)"),
        modality: str | None = Query(None, description="comma-separated modalities, e.g. adc,mab"),
        cluster: str | None = Query(None, description="comma-separated cluster ids"),
        min_score: float | None = Query(None, ge=0, le=1, description="minimum development score"),
    ):
        clusters = None
        if cluster:
            try:
                clusters = [int(c) for c in _csv(cluster) or []]
            except ValueError as e:
                raise HTTPException(422, "cluster must be a comma-separated list of integers") from e
        return s.points(year_min=year_min, year_max=year_max, modality=_csv(modality), cluster=clusters, min_score=min_score)

    @app.get("/api/search")
    def search(s: S, q: str = Query(..., min_length=1, max_length=200), limit: int = Query(50, ge=1, le=500)):
        return s.search(q, limit=limit)

    @app.get("/api/families/{family_id}")
    def family(s: S, family_id: str):
        out = s.family(family_id)
        if out is None:
            raise HTTPException(404, f"family {family_id} not found")
        return out

    @app.get("/api/clusters")
    def clusters(s: S):
        return s.clusters()

    @app.get("/api/emerging")
    def emerging(s: S):
        return s.emerging()

    @app.get("/api/whitespace")
    def whitespace(s: S):
        return s.whitespace()

    @app.get("/api/adc")
    def adc(s: S):
        return s.adc()

    return app


app = create_app()
