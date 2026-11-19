"""Read model over the export DuckDB, shared by the static JSON export and the API.

Both delivery modes (static files and the FastAPI backend) call the same methods, so the
JSON the web app receives is identical whichever mode it runs in. Everything returned is
plain JSON-safe Python (no numpy / pandas types, NaN -> None, dates as ISO strings).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from oncopatent.vocab import (
    AMBIGUOUS_ALIASES,
    MODALITIES,
    MODALITY_LABELS,
    TARGETS,
    alias_index,
    normalize_target,
)

# Table names inside the export DuckDB (stable, window-independent; the window is in export_meta).
SUMMARY_TABLE = "family_summary"
META_TABLE = "export_meta"

# Friendlier target labels for the UI (symbol -> common name). Falls back to the first short alias.
_PREFERRED_TARGET_LABELS = {
    "ERBB2": "HER2", "ERBB3": "HER3", "TACSTD2": "TROP2", "NECTIN4": "Nectin-4", "CLDN18": "Claudin 18.2",
    "CD276": "B7-H3", "SLC39A6": "LIV-1", "FOLR1": "FRα", "FOLH1": "PSMA", "MS4A1": "CD20", "TNFRSF17": "BCMA",
    "CD3E": "CD3", "PDCD1": "PD-1", "CD274": "PD-L1", "CTLA4": "CTLA-4", "LAG3": "LAG-3", "HAVCR2": "TIM-3",
    "CTAG1B": "NY-ESO-1", "MAGEA4": "MAGE-A4", "VEGFA": "VEGF-A", "KDR": "VEGFR2", "CEACAM5": "CEACAM5",
    "MUC16": "CA-125", "PARP1": "PARP1", "ESR1": "ERα", "AR": "AR", "CD19": "CD19", "MET": "c-MET",
    "CDH6": "CDH6", "MSLN": "Mesothelin", "EGFR": "EGFR", "MUC1": "MUC1", "KRAS": "KRAS", "BRAF": "BRAF", "KIT": "KIT",
    "FGFR2": "FGFR2",
}

FEATURE_LABELS = {
    "n_independent_claims": "Independent claims",
    "mean_indep_claim_words": "Independent-claim length (words)",
    "claim_type_com": "Composition-of-matter claim",
    "modality_novelty": "Modality novelty",
    "target_novelty": "Target novelty",
    "assignee_size_log": "Assignee size (log)",
    "assignee_prior_programs": "Assignee prior programs",
    "family_size": "Family size",
    "n_jurisdictions": "Jurisdictions",
    "fwd_citations_36m": "Forward citations (36 mo)",
    "embedding_novelty": "Embedding novelty vs prior art",
    "n_backward_citations": "Backward citations",
    "priority_year": "Priority year",
}

# feature names a devmodel may use to store the SHAP base value as a pseudo-row
BASE_VALUE_FEATURES = ("__base__", "_base_value", "base_value", "expected_value", "__expected_value__")

TIER_LABELS = {2: "Trial in window", 1: "SEC / press signal only", 0: "No signal in window"}


# --------------------------------------------------------------------------------------
# JSON hygiene
# --------------------------------------------------------------------------------------


def clean(o: Any) -> Any:
    """Recursively convert numpy/pandas objects into JSON-safe Python."""
    if o is None or isinstance(o, (str, bool)):
        return o
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, int):
        return o
    if o is pd.NaT or o is pd.NA:
        return None
    if isinstance(o, pd.Timestamp):
        return None if pd.isna(o) else o.date().isoformat()
    if isinstance(o, np.datetime64):
        ts = pd.Timestamp(o)
        return None if pd.isna(ts) else ts.date().isoformat()
    if isinstance(o, dt.datetime):
        return o.date().isoformat()
    if isinstance(o, dt.date):
        return o.isoformat()
    try:
        if pd.isna(o):
            return None
    except (TypeError, ValueError):
        pass
    return str(o)


def as_list(v: Any) -> list:
    if v is None:
        return []
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return list(v)
    try:
        if pd.isna(v):
            return []
    except (TypeError, ValueError):
        pass
    return [v]


def opt_int(v: Any) -> int | None:
    try:
        if v is None or pd.isna(v):
            return None
    except (TypeError, ValueError):
        return None
    return int(v)


def opt_float(v: Any, nd: int | None = None) -> float | None:
    try:
        if v is None or pd.isna(v):
            return None
    except (TypeError, ValueError):
        return None
    f = float(v)
    if math.isinf(f):
        return None
    return round(f, nd) if nd is not None else f


def target_label(sym: str | None) -> str | None:
    if not sym:
        return sym
    if sym in _PREFERRED_TARGET_LABELS:
        return _PREFERRED_TARGET_LABELS[sym]
    # a short, upper-case-ish alias (e.g. "BCMA", "TROP2"); never an ambiguous one ("B4", "neu")
    for a in TARGETS.get(sym, []):
        if a in AMBIGUOUS_ALIASES or len(a) > 10 or " " in a:
            continue
        if sum(ch.isupper() for ch in a) >= 2:
            return a
    return sym


def feature_label(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("modality_") and name[9:] in MODALITY_LABELS:
        return f"Modality: {MODALITY_LABELS[name[9:]]}"
    if name.startswith("claim_type_"):
        return "Claim type: " + name[11:].replace("_", " ")
    return name.replace("_", " ").strip().capitalize()


def modality_label(m: str | None) -> str | None:
    return MODALITY_LABELS.get(m, m.replace("_", " ").capitalize() if m else m) if m else None


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def parse_yearly_counts(v: Any) -> dict[int, int]:
    if v is None:
        return {}
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            return {}
    if isinstance(v, dict):
        out = {}
        for k, n in v.items():
            try:
                out[int(k)] = int(n)
            except (TypeError, ValueError):
                continue
        return dict(sorted(out.items()))
    return {}


# --------------------------------------------------------------------------------------
# Store
# --------------------------------------------------------------------------------------


class Store:
    """Query layer. Holds one DuckDB connection; per-call cursors keep it thread-safe."""

    def __init__(self, con: duckdb.DuckDBPyConnection, path: Path | None = None):
        self.con = con
        self.path = path
        self._lock = threading.Lock()
        self.tables: set[str] = {r[0] for r in con.execute("select table_name from information_schema.tables").fetchall()}
        if SUMMARY_TABLE not in self.tables:
            raise RuntimeError(f"{path or 'database'} has no {SUMMARY_TABLE} table - run the export stage")
        self._meta = self._load_meta()
        self.summary = self._df(f"select * from {SUMMARY_TABLE}")
        self.summary["family_id"] = self.summary["family_id"].astype(str)
        self.by_id = self.summary.set_index("family_id", drop=False)
        self.clusters_df = self._df("select * from clusters") if "clusters" in self.tables else None
        self._dicts = self._build_dicts()
        self._cache: dict[str, Any] = {}

    # ---------------- construction ----------------
    @classmethod
    def open(cls, path: str | Path, read_only: bool = True, in_memory: bool = False) -> Store:
        """Open the export database.

        ``in_memory=True`` copies it into an in-memory DuckDB and releases the file, so the export
        stage can replace it while a server is running (Windows locks open files).
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run `python -m oncopatent run export` first")
        if in_memory:
            con = duckdb.connect(":memory:")
            src = str(path).replace("\\", "/").replace("'", "''")
            con.execute(f"attach '{src}' as src (read_only)")
            con.execute("copy from database src to memory")
            con.execute("detach src")
            return cls(con, path)
        return cls(duckdb.connect(str(path), read_only=read_only), path)

    def close(self) -> None:
        self.con.close()

    def _df(self, sql: str, params: list | None = None) -> pd.DataFrame:
        cur = self.con.cursor()
        try:
            return cur.execute(sql, params or []).df()
        finally:
            cur.close()

    def has(self, table: str) -> bool:
        return table in self.tables

    def _load_meta(self) -> dict:
        if META_TABLE not in self.tables:
            return {}
        rows = self.con.execute(f"select key, value from {META_TABLE}").fetchall()
        return {k: json.loads(v) for k, v in rows}

    def _build_dicts(self) -> dict[str, list]:
        s = self.summary
        mods_present = [m for m in MODALITIES if m in set(s["modality"].dropna())]
        mods_extra = sorted(set(s["modality"].dropna()) - set(mods_present))
        mods = mods_present + mods_extra + (["unknown"] if s["modality"].isna().any() else [])
        tcount = s["top_target"].dropna().value_counts()
        targets = tcount.index.tolist()
        acount = s["assignee"].fillna("Unknown").value_counts()
        return dict(modality=mods, target=targets, assignee=acount.index.tolist())

    # ---------------- meta ----------------
    def meta(self) -> dict:
        return clean(self._meta.get("meta", {}))

    @property
    def dataset(self) -> str:
        return str(self.meta().get("dataset", "unknown"))

    @property
    def link_weights(self) -> dict:
        return self.meta().get("link_weights", {})

    # ---------------- points ----------------
    def points(
        self,
        year_min: int | None = None,
        year_max: int | None = None,
        modality: list[str] | None = None,
        cluster: list[int] | None = None,
        min_score: float | None = None,
    ) -> dict:
        s = self.summary[self.summary["x"].notna() & self.summary["y"].notna()]
        if year_min is not None:
            s = s[s["priority_year"] >= year_min]
        if year_max is not None:
            s = s[s["priority_year"] <= year_max]
        if modality:
            s = s[s["modality"].isin(modality)]
        if cluster:
            s = s[s["cluster_id"].isin(cluster)]
        if min_score is not None:
            s = s[s["score"].fillna(-1) >= min_score]
        d = self._dicts
        mod_idx = {m: i for i, m in enumerate(d["modality"])}
        tgt_idx = {t: i for i, t in enumerate(d["target"])}
        asg_idx = {a: i for i, a in enumerate(d["assignee"])}
        full = self.summary[self.summary["x"].notna()]
        out = {
            "n": int(len(s)),
            "n_total": int(len(full)),
            "id": s["family_id"].tolist(),
            "x": [round(float(v), 3) for v in s["x"]],
            "y": [round(float(v), 3) for v in s["y"]],
            "cluster": [int(v) if pd.notna(v) else -1 for v in s["cluster_id"]],
            "modality": [mod_idx.get(m if isinstance(m, str) else "unknown", len(d["modality"]) - 1) for m in s["modality"]],
            "score": [opt_float(v, 3) for v in s["score"]],
            "year": [opt_int(v) for v in s["priority_year"]],
            "target": [tgt_idx.get(t, -1) if isinstance(t, str) else -1 for t in s["top_target"]],
            "assignee": [asg_idx.get(a if isinstance(a, str) else "Unknown", -1) for a in s["assignee"]],
            "tier": [opt_int(v) for v in s["tier"]],
            "dict": {
                "modality": d["modality"],
                "modality_label": [modality_label(m) if m != "unknown" else "Unknown" for m in d["modality"]],
                "target": d["target"],
                "target_label": [target_label(t) for t in d["target"]],
                "assignee": d["assignee"],
            },
            "bounds": {
                "x": [opt_float(full["x"].min(), 3), opt_float(full["x"].max(), 3)],
                "y": [opt_float(full["y"].min(), 3), opt_float(full["y"].max(), 3)],
            },
            "years": [opt_int(self.summary["priority_year"].min()), opt_int(self.summary["priority_year"].max())],
        }
        return out

    # ---------------- clusters ----------------
    def _summary_for(self, ids: list[str]) -> list[dict]:
        out = []
        for fid in ids:
            fid = str(fid)
            if fid in self.by_id.index:
                out.append(self._family_brief(self.by_id.loc[fid]))
        return out

    @staticmethod
    def _family_brief(r: pd.Series) -> dict:
        return {
            "family_id": str(r["family_id"]),
            "title": r.get("title"),
            "assignee": r.get("assignee"),
            "year": opt_int(r.get("priority_year")),
            "modality": r.get("modality") if isinstance(r.get("modality"), str) else None,
            "top_target": r.get("top_target") if isinstance(r.get("top_target"), str) else None,
            "targets": [str(t) for t in as_list(r.get("targets"))],
            "payload": r.get("payload") if isinstance(r.get("payload"), str) else None,
            "linker": r.get("linker") if isinstance(r.get("linker"), str) else None,
            "drug_codes": [str(t) for t in as_list(r.get("drug_codes"))],
            "score": opt_float(r.get("score"), 4),
            "tier": opt_int(r.get("tier")),
            "cluster_id": opt_int(r.get("cluster_id")),
        }

    def clusters(self) -> list[dict]:
        if "clusters" in self._cache:
            return self._cache["clusters"]
        s = self.summary
        mapped = s[s["cluster_id"].notna() & (s["cluster_id"] >= 0)]
        stats = mapped.groupby("cluster_id").agg(
            cx=("x", "mean"), cy=("y", "mean"), n=("family_id", "size"), mean_score=("score", "mean"),
            n_adc=("modality", lambda m: int((m == "adc").sum())),
        )
        rows: list[dict] = []
        if self.clusters_df is not None and len(self.clusters_df):
            src = self.clusters_df[self.clusters_df["cluster_id"] >= 0]
            for r in src.itertuples(index=False):
                r = r._asdict()
                cid = int(r["cluster_id"])
                st = stats.loc[cid] if cid in stats.index else None
                yc = parse_yearly_counts(r.get("yearly_counts"))
                if not yc:
                    yc = self._yearly_counts(cid)
                rows.append(self._cluster_row(cid, r.get("label") or f"Cluster {cid}", int(r.get("size") or (st["n"] if st is not None else 0)),
                                              st, yc, r))
        else:  # derive minimal clusters from the points if the landscape table is missing
            for cid, st in stats.iterrows():
                cid = int(cid)
                sub = mapped[mapped["cluster_id"] == cid]
                tops = pd.Series([t for ts in sub["targets"] for t in as_list(ts)]).value_counts().index[:5].tolist()
                r = dict(top_targets=tops, top_modalities=sub["modality"].value_counts().index[:3].tolist(),
                         top_assignees=sub["assignee"].value_counts().index[:5].tolist(),
                         representative_family_ids=sub.sort_values("score", ascending=False)["family_id"].head(5).tolist())
                rows.append(self._cluster_row(cid, f"Cluster {cid}", int(st["n"]), st, self._yearly_counts(cid), r))
        rows.sort(key=lambda c: (c["emergence_rank"] if c["emergence_rank"] is not None else 1e9, -c["size"]))
        self._cache["clusters"] = rows
        return rows

    def _yearly_counts(self, cid: int) -> dict[int, int]:
        s = self.summary
        yc = s[s["cluster_id"] == cid]["priority_year"].value_counts().sort_index()
        return {int(k): int(v) for k, v in yc.items()}

    def _cluster_row(self, cid: int, label: str, size: int, st, yc: dict[int, int], r: dict) -> dict:
        reps = [str(x) for x in as_list(r.get("representative_family_ids"))]
        return {
            "cluster_id": cid,
            "label": label,
            "size": size,
            "centroid": [opt_float(st["cx"], 3), opt_float(st["cy"], 3)] if st is not None else None,
            "top_targets": [{"symbol": t, "label": target_label(t)} for t in map(str, as_list(r.get("top_targets")))],
            "top_modalities": [{"key": m, "label": modality_label(m)} for m in map(str, as_list(r.get("top_modalities")))],
            "top_assignees": [str(a) for a in as_list(r.get("top_assignees"))],
            "representative": self._summary_for(reps),
            "yearly_counts": [[int(y), int(n)] for y, n in sorted(yc.items())],
            "growth_rate": opt_float(r.get("growth_rate"), 4),
            "emergence_score": opt_float(r.get("emergence_score"), 4),
            "emergence_rank": opt_int(r.get("emergence_rank")),
            "forecast_citation_score": opt_float(r.get("forecast_citation_score"), 4),
            "mean_score": opt_float(st["mean_score"], 4) if st is not None else None,
            "n_adc": int(st["n_adc"]) if st is not None else 0,
            "share_adc": round(float(st["n_adc"]) / max(1, float(st["n"])), 4) if st is not None else 0.0,
            # therapeutic scope (landscape.scope): therapeutic | mixed | non_therapeutic; None for older exports
            "scope": str(r["scope"]) if isinstance(r.get("scope"), str) else None,
            "therapeutic_share": opt_float(r.get("therapeutic_share"), 3),
            "emergence_rank_therapeutic": opt_int(r.get("emergence_rank_therapeutic")),
            "size_with_soft": opt_int(r.get("size_with_soft")),
        }

    def cluster_labels(self) -> dict[int, str]:
        return {c["cluster_id"]: c["label"] for c in self.clusters()}

    # ---------------- emerging ----------------
    def emerging(self) -> dict:
        cl = self.clusters()
        meta = self.meta()
        years_all = sorted({y for c in cl for y, _ in c["yearly_counts"]})
        gnn = self.has("gnn_forecast")
        top_forecast: list[dict] = []
        if gnn:
            s = self.summary[self.summary["forecast"].notna()].sort_values("forecast", ascending=False).head(15)
            for _, r in s.iterrows():
                b = self._family_brief(r)
                b["forecast"] = opt_float(r["forecast"], 4)
                b["forecast_pct"] = opt_float(r.get("forecast_pct"), 4)
                top_forecast.append(b)
        ranked = [c for c in cl if c["emergence_score"] is not None]
        ranked.sort(key=lambda c: c["emergence_rank"] if c["emergence_rank"] is not None else -c["emergence_score"])
        return clean({
            "available": bool(ranked),
            "recent_years": meta.get("emergence_recent_years"),
            "years": [years_all[0], years_all[-1]] if years_all else None,
            "gnn_available": gnn,
            "gnn_split_year": meta.get("gnn_split_year"),
            "clusters": ranked or cl,
            "top_forecast_families": top_forecast,
        })

    # ---------------- white space ----------------
    def whitespace(self) -> dict:
        if not self.has("whitespace"):
            return {"available": False, "rows": [], "source": None}
        df = self._df("select * from whitespace order by whitespace_score desc nulls last")
        rows = []
        for r in df.itertuples(index=False):
            r = r._asdict()
            mod = r.get("modality") if isinstance(r.get("modality"), str) else None
            rows.append({
                "topic": str(r["topic"]),
                "topic_label": target_label(str(r["topic"])),
                "modality": mod,
                "modality_label": modality_label(mod),
                "n_patents_recent": opt_int(r.get("n_patents_recent")),
                "n_patents_prev": opt_int(r.get("n_patents_prev")),
                "n_pubs_recent": opt_int(r.get("n_pubs_recent")),
                "n_pubs_prev": opt_int(r.get("n_pubs_prev")),
                "patent_growth": opt_float(r.get("patent_growth"), 4),
                "pub_growth": opt_float(r.get("pub_growth"), 4),
                "whitespace_score": opt_float(r.get("whitespace_score"), 4),
                "source": r.get("source"),
            })
        sources = sorted({r["source"] for r in rows if r["source"]})
        return clean({"available": True, "source": sources[0] if len(sources) == 1 else sources,
                      "recent_years": self.meta().get("whitespace_recent_years"), "rows": rows})

    # ---------------- ADC showcase ----------------
    def adc(self) -> dict:
        if "adc" in self._cache:
            return self._cache["adc"]
        s = self.summary
        a = s[s["modality"] == "adc"]
        n_all = int(len(s))
        if a.empty:
            return {"available": False, "n_adc": 0, "n_total": n_all}

        def breakdown(col: str) -> list[dict]:
            g = a.assign(_k=a[col].fillna("Not disclosed")).groupby("_k").agg(n=("family_id", "size"), mean_score=("score", "mean"),
                                                                              first_year=("priority_year", "min"))
            g = g.sort_values("n", ascending=False)
            return [{"name": str(k), "n": int(v["n"]), "mean_score": opt_float(v["mean_score"], 4), "first_year": opt_int(v["first_year"])}
                    for k, v in g.iterrows()]

        def matrix(row_col: str, col_col: str, rows_top: int, cols_top: int, explode_cols: bool = False) -> dict:
            df = a[[row_col, col_col, "family_id"]].copy()
            if explode_cols:
                df = df.explode(col_col)
            df[row_col] = df[row_col].fillna("Not disclosed")
            df = df[df[col_col].notna()]
            rk = df[row_col].value_counts().index[:rows_top].tolist()
            ck = df[col_col].value_counts().index[:cols_top].tolist()
            ct = pd.crosstab(df[row_col], df[col_col]).reindex(index=rk, columns=ck, fill_value=0)
            return {"rows": [str(r) for r in rk], "cols": [str(c) for c in ck], "values": ct.to_numpy().astype(int).tolist()}

        pt = matrix("payload", "targets", 10, 12, explode_cols=True)
        pt["col_labels"] = [target_label(c) for c in pt["cols"]]
        lp = matrix("linker", "payload", 8, 10)
        yc = a.assign(_p=a["payload"].fillna("Not disclosed")).groupby(["priority_year", "_p"]).size()
        payload_order = [p["name"] for p in breakdown("payload")][:6]
        years = sorted(int(y) for y in a["priority_year"].dropna().unique())
        by_year = []
        for y in years:
            row = {"year": y, "n": int(yc.loc[y].sum()) if y in yc.index.get_level_values(0) else 0, "by_payload": {}}
            for p in payload_order:
                row["by_payload"][p] = int(yc.get((y, p), 0))
            row["by_payload"]["Other"] = row["n"] - sum(row["by_payload"].values())
            by_year.append(row)
        targets = a.explode("targets")["targets"].dropna().value_counts()
        top = a.sort_values("score", ascending=False).head(25)
        cl = [c for c in self.clusters() if c["n_adc"] >= max(5, 0.02 * len(a)) or c["share_adc"] >= 0.3]
        cl.sort(key=lambda c: -c["n_adc"])
        out = clean({
            "available": True,
            "n_adc": int(len(a)),
            "n_total": n_all,
            "share": round(len(a) / max(1, n_all), 4),
            "mean_score": opt_float(a["score"].mean(), 4),
            "mean_score_all": opt_float(s["score"].mean(), 4),
            "n_with_trial": int((a["tier"] == 2).sum()),
            "payloads": breakdown("payload"),
            "linkers": breakdown("linker"),
            "targets": [{"symbol": str(t), "label": target_label(str(t)), "n": int(n)} for t, n in targets.head(15).items()],
            "payload_target": pt,
            "linker_payload": lp,
            "by_year": by_year,
            "payload_order": payload_order + ["Other"],
            "top_families": [self._family_brief(r) for _, r in top.iterrows()],
            "clusters": [{k: c[k] for k in ("cluster_id", "label", "size", "n_adc", "share_adc", "mean_score", "emergence_rank",
                                            "growth_rate", "top_targets", "centroid")} for c in cl],
        })
        self._cache["adc"] = out
        return out

    # ---------------- search ----------------
    def search(self, q: str, limit: int = 50) -> dict:
        q = (q or "").strip()
        if not q:
            return {"query": q, "target": None, "total": 0, "results": [], "ids": []}
        s = self.summary
        sym = normalize_target(q)
        ql = q.lower()
        score = pd.Series(0.0, index=s.index)
        reasons: dict[int, list[str]] = {}

        def add(mask: pd.Series, pts: float, why: str):
            nonlocal score
            score = score + mask.astype(float) * pts
            for i in np.flatnonzero(mask.to_numpy()):
                reasons.setdefault(int(i), []).append(why)

        if sym:
            add(s["targets"].map(lambda ts: sym in [str(t) for t in as_list(ts)]), 4.0, "target")
        add(s["drug_codes"].map(lambda ds: any(ql == str(d).lower() or ql in str(d).lower() for d in as_list(ds))), 3.0, "drug code")
        add(s["assignees_text"].fillna("").str.contains(ql, regex=False), 2.0, "assignee")
        if len(ql) >= 3:
            add(s["title"].fillna("").str.lower().str.contains(ql, regex=False), 1.0, "title")
            add((s["payload"].fillna("").str.lower() == ql) | (s["linker"].fillna("").str.lower() == ql), 1.5, "payload/linker")
        hit = score > 0
        ranked = s[hit].assign(_s=score[hit], _sc=s.loc[hit, "score"].fillna(-1)).sort_values(["_s", "_sc"], ascending=False)
        results = []
        pos = {idx: i for i, idx in enumerate(s.index)}
        for idx, r in ranked.head(limit).iterrows():
            b = self._family_brief(r)
            b["match"] = reasons.get(pos[idx], [])
            results.append(b)
        return clean({
            "query": q,
            "target": sym,
            "target_label": target_label(sym) if sym else None,
            "total": int(hit.sum()),
            "results": results,
            "ids": ranked["family_id"].head(5000).tolist(),
        })

    def search_index(self) -> dict:
        """Compact index so the static site can run the same search client-side."""
        s = self.summary
        present = {str(t) for ts in s["targets"] for t in as_list(ts)}
        aliases = {a: sym for a, sym in alias_index().items() if sym in present}
        return clean({
            "aliases": aliases,
            "target_labels": {sym: target_label(sym) for sym in sorted(present)},
            "id": s["family_id"].tolist(),
            "title": s["title"].fillna("").tolist(),
            "assignees": s["assignees_text"].fillna("").tolist(),
            "targets": [" ".join(map(str, as_list(t))) for t in s["targets"]],
            "drug_codes": [" ".join(map(str, as_list(t))) for t in s["drug_codes"]],
            "payload": [p if isinstance(p, str) else "" for p in s["payload"]],
            "linker": [p if isinstance(p, str) else "" for p in s["linker"]],
        })

    # ---------------- family detail ----------------
    def family(self, family_id: str) -> dict | None:
        fid = str(family_id)
        if fid not in self.by_id.index:
            return None

        def q(table: str, where: str = "family_id = ?", params: list | None = None, order: str = "") -> pd.DataFrame | None:
            if not self.has(table):
                return None
            return self._df(f"select * from {table} where {where} {order}", params or [fid])

        links = q("links", order="order by confidence desc")
        cands = q("link_candidates", order="order by confidence desc")
        records = self._records_for(links, cands)
        return self.assemble_family(
            base=_first(q("families")),
            label=_first(q("labels")),
            score=_first(q("dev_scores")),
            shap=q("shap"),
            links=links,
            candidates=cands,
            records=records,
            neighbors=q("neighbors", order="order by rank"),
            forecast=_first(q("gnn_forecast")),
            n_forward=self._count("family_citations", "cited_family_id", fid),
            n_backward_in=self._count("family_citations", "citing_family_id", fid),
            n_candidates_below=self._n_below(fid),
        )

    def _n_below(self, fid: str) -> int | None:
        if not self.has("link_candidate_counts"):
            return None
        cur = self.con.cursor()
        try:
            r = cur.execute("select n_below from link_candidate_counts where family_id = ?", [fid]).fetchone()
            return int(r[0]) if r else 0
        finally:
            cur.close()

    def _count(self, table: str, col: str, fid: str) -> int | None:
        if not self.has(table):
            return None
        cur = self.con.cursor()
        try:
            return int(cur.execute(f"select count(*) from {table} where {col} = ?", [fid]).fetchone()[0])
        finally:
            cur.close()

    def _records_for(self, *frames: pd.DataFrame | None) -> dict[tuple[str, str], dict]:
        ids = {"ctgov": set(), "sec": set()}
        for f in frames:
            if f is None or f.empty:
                continue
            for src, rid in zip(f["source"], f["record_id"]):
                ids.setdefault(str(src), set()).add(str(rid))
        out: dict[tuple[str, str], dict] = {}
        if ids.get("ctgov") and self.has("trials"):
            df = self._df(f"select * from trials where nct_id in ({','.join('?' * len(ids['ctgov']))})", list(ids["ctgov"]))
            out.update({("ctgov", str(r["nct_id"])): r for r in df.to_dict("records")})
        if ids.get("sec") and self.has("sec_filings"):
            df = self._df(f"select * from sec_filings where accession_no in ({','.join('?' * len(ids['sec']))})", list(ids["sec"]))
            out.update({("sec", str(r["accession_no"])): r for r in df.to_dict("records")})
        return out

    FAMILY_TABLES = ("families", "labels", "dev_scores", "shap", "links", "link_candidates", "neighbors", "gnn_forecast")

    def iter_families(self, chunk: int = 20_000) -> Iterator[dict]:
        """Bulk variant of family() for the static export. Streams family-id ranges (tables are stored sorted by
        family_id), so memory stays bounded by one chunk instead of whole tables (tens of millions of rows)."""
        records: dict[tuple[str, str], dict] = {}
        if self.has("trials"):
            records.update({("ctgov", str(r["nct_id"])): r for r in self._df("select * from trials").to_dict("records")})
        if self.has("sec_filings"):
            records.update({("sec", str(r["accession_no"])): r for r in self._df("select * from sec_filings").to_dict("records")})
        fwd = bwd = None
        if self.has("family_citations"):
            fwd = self._df("select cited_family_id::varchar as f, count(*) as n from family_citations group by 1").set_index("f")["n"]
            bwd = self._df("select citing_family_id::varchar as f, count(*) as n from family_citations group by 1").set_index("f")["n"]
        below = None
        if self.has("link_candidate_counts"):
            below = self._df("select family_id, n_below from link_candidate_counts").set_index("family_id")["n_below"]

        ids = sorted(self.summary["family_id"].tolist())
        for i in range(0, len(ids), chunk):
            part = ids[i:i + chunk]
            tables = {}
            for t in self.FAMILY_TABLES:
                if self.has(t):
                    df = self._df(f"select * from {t} where family_id >= ? and family_id <= ?", [part[0], part[-1]])
                    df["family_id"] = df["family_id"].astype(str)
                    tables[t] = df
            groups = {t: {k: g for k, g in df.groupby("family_id", sort=False)} for t, df in tables.items()
                      if t in ("shap", "links", "link_candidates", "neighbors")}
            singles = {t: df.drop_duplicates("family_id").set_index("family_id", drop=False) for t, df in tables.items()
                       if t in ("families", "labels", "dev_scores", "gnn_forecast")}

            def one(t: str, fid: str, singles=singles):
                d = singles.get(t)
                return d.loc[fid].to_dict() if d is not None and fid in d.index else None

            for fid in part:
                yield self.assemble_family(
                    base=one("families", fid), label=one("labels", fid), score=one("dev_scores", fid),
                    shap=groups.get("shap", {}).get(fid), links=groups.get("links", {}).get(fid),
                    candidates=groups.get("link_candidates", {}).get(fid), records=records,
                    neighbors=groups.get("neighbors", {}).get(fid), forecast=one("gnn_forecast", fid),
                    n_forward=int(fwd.get(fid, 0)) if fwd is not None else None,
                    n_backward_in=int(bwd.get(fid, 0)) if bwd is not None else None,
                    n_candidates_below=int(below.get(fid, 0)) if below is not None else None,
                )

    def assemble_family(self, *, base, label, score, shap, links, candidates, records, neighbors, forecast,
                        n_forward, n_backward_in, n_candidates_below: int | None = None) -> dict:
        if base is None:
            raise ValueError("family row missing")
        fid = str(base["family_id"])
        sm = self.by_id.loc[fid]
        meta = self.meta()
        weights = meta.get("link_weights") or {}
        min_conf = meta.get("min_confidence")
        is_real = meta.get("dataset") == "real"
        cl_labels = self.cluster_labels()

        ext = None
        if isinstance(sm.get("modality"), str) or as_list(sm.get("targets")):
            ext = {
                "targets": [{"symbol": str(t), "label": target_label(str(t))} for t in as_list(sm.get("targets"))],
                "modality": sm.get("modality") if isinstance(sm.get("modality"), str) else None,
                "modality_label": modality_label(sm.get("modality") if isinstance(sm.get("modality"), str) else None),
                "payload": sm.get("payload") if isinstance(sm.get("payload"), str) else None,
                "linker": sm.get("linker") if isinstance(sm.get("linker"), str) else None,
                "indications": [str(i) for i in as_list(sm.get("indications"))],
                "claim_type": sm.get("claim_type") if isinstance(sm.get("claim_type"), str) else None,
                "drug_codes": [str(d) for d in as_list(sm.get("drug_codes"))],
                "extractor": sm.get("extractor") if isinstance(sm.get("extractor"), str) else None,
                "prompt_version": sm.get("prompt_version") if isinstance(sm.get("prompt_version"), str) else None,
                "valid": bool(sm.get("valid")) if sm.get("valid") is not None and not pd.isna(sm.get("valid")) else None,
            }

        lab = None
        if label is not None:
            tier = opt_int(label.get("tier"))
            lab = {
                "status": label.get("status"), "tier": tier, "tier_label": TIER_LABELS.get(tier) if tier is not None else None,
                "window_years": opt_int(label.get("window_years")), "window_end": clean(label.get("window_end")),
                "first_trial_date": clean(label.get("first_trial_date")), "first_sec_date": clean(label.get("first_sec_date")),
                "max_link_confidence": opt_float(label.get("max_link_confidence"), 4),
                "n_linked_trials": opt_int(label.get("n_linked_trials")), "n_linked_filings": opt_int(label.get("n_linked_filings")),
            }

        sc = None
        if score is not None and opt_float(score.get("score")) is not None:
            p = float(score["score"])
            contribs, base_value, method = [], None, None
            if shap is not None and len(shap):
                sh = shap.copy()
                is_base = sh["feature"].isin(BASE_VALUE_FEATURES)
                if is_base.any():
                    base_value = float(sh.loc[is_base, "shap"].iloc[0])
                    method = "stored"
                sh = sh[~is_base]
                total = float(sh["shap"].sum())
                if base_value is None:
                    base_value = _logit(p) - total
                    method = "derived"
                sh = sh.assign(_abs=sh["shap"].abs()).sort_values("_abs", ascending=False)
                topk = sh.head(10)
                for r in topk.itertuples(index=False):
                    contribs.append({"feature": str(r.feature), "label": feature_label(str(r.feature)),
                                     "value": opt_float(r.value, 4), "shap": opt_float(r.shap, 5)})
                rest = sh.iloc[10:]
                other = {"n": int(len(rest)), "shap": round(float(rest["shap"].sum()), 5)} if len(rest) else None
            else:
                other = None
            sc = {
                "score": round(p, 5),
                "score_tier2": opt_float(score.get("score_multiclass_tier2"), 5),
                "split": score.get("split"),
                "percentile": opt_float(sm.get("score_pct"), 4),
                "base_value": round(base_value, 5) if base_value is not None else None,
                "base_value_method": method,
                "logit": round(_logit(p), 5),
                "space": "log-odds",
                "contributions": contribs,
                "other": other,
            }

        def link_rows(df: pd.DataFrame | None, limit: int | None = None) -> list[dict]:
            if df is None or df.empty:
                return []
            out = []
            for r in df.head(limit).to_dict("records") if limit else df.to_dict("records"):
                src = str(r.get("source"))
                rid = str(r.get("record_id"))
                rec = records.get((src, rid)) or {}
                comps = {k: opt_float(r.get(f"{k}_score"), 4) for k in ("assignee", "target", "modality", "drug_code", "time")}
                record = {}
                if src == "ctgov" and rec:
                    record = {"title": rec.get("title"), "sponsor": rec.get("sponsor"), "phases": [str(x) for x in as_list(rec.get("phases"))],
                              "study_type": rec.get("study_type"), "conditions": [str(x) for x in as_list(rec.get("conditions"))],
                              "interventions": [str(x) for x in as_list(rec.get("interventions"))],
                              "start_date": clean(rec.get("start_date")), "url": rec.get("source_url")
                              or f"https://clinicaltrials.gov/study/{rid}"}
                elif src == "sec" and rec:
                    record = {"title": f"{rec.get('form')} - {rec.get('company_name')}", "company_name": rec.get("company_name"),
                              "form": rec.get("form"), "filed_date": clean(rec.get("filed_date")), "snippet": rec.get("snippet"),
                              "drug_codes": [str(x) for x in as_list(rec.get("drug_codes"))], "url": rec.get("source_url")}
                conf = opt_float(r.get("confidence"), 4)
                out.append({
                    "source": src, "record_id": rid, "record_date": clean(r.get("record_date")), "sponsor": r.get("sponsor"),
                    "confidence": conf, "lag_years": opt_float(r.get("lag_years"), 2),
                    "is_interventional": bool(r.get("is_interventional")) if r.get("is_interventional") is not None else None,
                    "phase": r.get("phase") or None, "components": comps,
                    "contributions": {k: (round(float(weights[k]) * v, 4) if (k in weights and v is not None) else None)
                                      for k, v in comps.items()},
                    "above_threshold": (conf is not None and min_conf is not None and conf >= float(min_conf)),
                    "record": record,
                })
            return out

        def ordered(df: pd.DataFrame | None) -> pd.DataFrame | None:
            if df is None or df.empty:
                return df
            return df.sort_values(["confidence", "source", "record_id"], ascending=[False, True, True], kind="mergesort")

        links, candidates = ordered(links), ordered(candidates)
        links_out = link_rows(links)
        linked_keys = {(lnk["source"], lnk["record_id"]) for lnk in links_out}
        below = None
        if candidates is not None and len(candidates):
            c = candidates[[(str(s_), str(r_)) not in linked_keys for s_, r_ in zip(candidates["source"], candidates["record_id"])]]
            # the export keeps only the top-k unlinked candidates; the full count comes from link_candidate_counts
            below = {"n": int(n_candidates_below if n_candidates_below is not None else len(c)), "top": link_rows(c, 5)}

        nbrs = []
        if neighbors is not None and len(neighbors):
            for r in neighbors.sort_values("rank").to_dict("records"):
                nid = str(r["neighbor_family_id"])
                if nid not in self.by_id.index:
                    continue
                b = self._family_brief(self.by_id.loc[nid])
                b.update(rank=opt_int(r.get("rank")), similarity=opt_float(r.get("similarity"), 4))
                nbrs.append(b)

        fc = None
        if forecast is not None:
            fc = {"predicted_future_citations": opt_float(forecast.get("predicted_future_citations"), 4),
                  "percentile": opt_float(sm.get("forecast_pct"), 4), "split_year": opt_int(forecast.get("split_year"))}

        pubnum = base.get("rep_publication_number")
        cid = opt_int(sm.get("cluster_id"))
        urls = {}
        if is_real and pubnum:
            urls["google_patents"] = f"https://patents.google.com/patent/{str(pubnum).replace('-', '')}/en"

        out = {
            "family_id": fid,
            "dataset": meta.get("dataset"),
            "title": base.get("title"),
            "abstract": base.get("abstract"),
            "independent_claims": [str(c) for c in as_list(base.get("independent_claims"))],
            "n_claims": opt_int(base.get("n_claims")),
            "n_independent_claims": opt_int(base.get("n_independent_claims")),
            "priority_date": clean(base.get("priority_date")),
            "earliest_filing_date": clean(base.get("earliest_filing_date")),
            "earliest_publication_date": clean(base.get("earliest_publication_date")),
            "priority_year": opt_int(base.get("priority_year")),
            "assignees": [str(a) for a in as_list(base.get("assignees"))],
            "assignee_primary": base.get("assignee_primary"),
            "inventors": [str(a) for a in as_list(base.get("inventors"))],
            "cpc_codes": [str(a) for a in as_list(base.get("cpc_codes"))],
            "cpc_main": base.get("cpc_main"),
            "countries": [str(a) for a in as_list(base.get("countries"))],
            "n_jurisdictions": opt_int(base.get("n_jurisdictions")),
            "publication_numbers": [str(a) for a in as_list(base.get("publication_numbers"))],
            "rep_publication_number": pubnum,
            "n_backward_citations": opt_int(base.get("n_backward_citations")),
            "n_forward_citations_in_subset": n_forward,
            "n_backward_citations_in_subset": n_backward_in,
            "extraction": ext,
            "cluster": {"cluster_id": cid, "label": cl_labels.get(cid, "Unclustered" if cid == -1 else f"Cluster {cid}")}
            if cid is not None else None,
            "point": {"x": opt_float(sm.get("x"), 3), "y": opt_float(sm.get("y"), 3)} if opt_float(sm.get("x")) is not None else None,
            "label": lab,
            "score": sc,
            "links": links_out,
            "below_threshold": below,
            "neighbors": nbrs,
            "forecast": fc,
            "urls": urls,
        }
        return clean(out)


def _first(df: pd.DataFrame | None) -> dict | None:
    if df is None or df.empty:
        return None
    return df.iloc[0].to_dict()
