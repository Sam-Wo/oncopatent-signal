"""Synthetic ground truth -> link-shaped frames (EVALUATION ONLY).

The synthetic world records which trials/filings truly belong to which patent family
(``truth_links.parquet``). These helpers turn that into the same shape as
``paths.links`` so the label builder can be run on truth and compared with the
link-derived labels. Nothing here may feed features or production labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _trial_meta(trials_jsonl: Path) -> pd.DataFrame:
    rows = []
    with open(trials_jsonl, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            ps = rec.get("protocolSection", {})
            nct = ps.get("identificationModule", {}).get("nctId")
            design = ps.get("designModule", {})
            rows.append({
                "record_id": nct,
                "is_interventional": str(design.get("studyType", "")).upper() == "INTERVENTIONAL",
                "phase": "/".join(design.get("phases") or []),
                "sponsor": ps.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name"),
            })
    return pd.DataFrame(rows, columns=["record_id", "is_interventional", "phase", "sponsor"])


def truth_links(synthetic_dir: Path) -> pd.DataFrame | None:
    """True family->record links in the ``paths.links`` column layout (confidence 1.0).

    Returns None when the synthetic truth tables are absent (real data)."""
    synthetic_dir = Path(synthetic_dir)
    tl_path = synthetic_dir / "truth_links.parquet"
    if not tl_path.exists():
        return None
    tl = pd.read_parquet(tl_path)
    meta = _trial_meta(synthetic_dir / "trials_raw.jsonl") if (synthetic_dir / "trials_raw.jsonl").exists() else None
    out = tl.copy()
    out["record_date"] = pd.to_datetime(out["record_date"])
    if meta is not None and len(meta):
        out = out.merge(meta, on="record_id", how="left")
    else:
        out["is_interventional"], out["phase"], out["sponsor"] = True, "", None
    out["is_interventional"] = (out["source"].eq("ctgov") & out["is_interventional"].astype("boolean").fillna(False).astype(bool))
    out["phase"] = out["phase"].fillna("")
    for c in ("assignee_score", "target_score", "modality_score", "drug_code_score", "time_score", "confidence"):
        out[c] = 1.0
    out["lag_years"] = 0.0
    cols = ["family_id", "source", "record_id", "record_date", "sponsor", "assignee_score", "target_score",
            "modality_score", "drug_code_score", "time_score", "confidence", "lag_years", "is_interventional", "phase"]
    return out[cols]
