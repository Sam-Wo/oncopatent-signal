"""White space: targets whose literature is booming while patent filings stay thin.

For each target we count patent families (priority year, complete years only) and publications in
two aligned calendar windows (recent N years vs the previous N years, ending at the last complete
patent priority year). Growth is an annualised log ratio with 0.5 pseudo-counts:

    g = log((R + 0.5) / (P + 0.5)) / N,   SE ~ sqrt(1/(R+0.5) + 1/(P+0.5)) / N

Both growths are expressed relative to their own field (all targets combined) because literature
and patents grow at different base rates, then shrunk with empirical Bayes (DerSimonian-Laird) so
that tiny counts cannot dominate. The score is

    whitespace_score = shrunk literature excess growth - shrunk patent excess growth
                       + density_weight * clip(median log patents-per-paper - log patents-per-paper, +-2)

i.e. literature outgrowing patents, optionally plus a bonus for patents being thin relative to the
literature in the recent window. ``density_weight`` defaults to 0 (pure growth gap): on the synthetic
world the density term slightly hurt recovery of the planted literature booms, and with zero-patent
targets it rewards absence rather than a boom.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from oncopatent.landscape.emergence import eb_shrink

THIN_CLIP = 2.0  # cap the density term: a target with zero patents must not win on thinness alone


def _growth(R, P, n: int, pseudo: float = 0.5):
    R = np.asarray(R, dtype=float) + pseudo
    P = np.asarray(P, dtype=float) + pseudo
    return np.log(R / P) / n, np.sqrt(1.0 / R + 1.0 / P) / n


def window_sums(counts: pd.DataFrame, key_cols: list[str], year_col: str, value_col: str, last_year: int,
                n: int) -> pd.DataFrame:
    rec = counts[(counts[year_col] > last_year - n) & (counts[year_col] <= last_year)]
    prev = counts[(counts[year_col] > last_year - 2 * n) & (counts[year_col] <= last_year - n)]
    a = rec.groupby(key_cols)[value_col].sum().rename("recent")
    b = prev.groupby(key_cols)[value_col].sum().rename("prev")
    return pd.concat([a, b], axis=1).fillna(0)


def score_whitespace(pat: pd.DataFrame, pubs: pd.DataFrame, n: int, density_weight: float = 0.0) -> pd.DataFrame:
    """pat: index=topic key, columns recent/prev (patent families). pubs: same for publications
    (index must cover the target level of ``pat``'s index). Returns the scored table."""
    df = pat.rename(columns={"recent": "n_patents_recent", "prev": "n_patents_prev"}).copy()
    tgt = df.index.get_level_values(0) if isinstance(df.index, pd.MultiIndex) else df.index
    pr = pubs.reindex(tgt)
    df["n_pubs_recent"] = pr["recent"].to_numpy()
    df["n_pubs_prev"] = pr["prev"].to_numpy()
    df = df[df["n_pubs_recent"].notna()].copy()
    for c in ("n_patents_recent", "n_patents_prev", "n_pubs_recent", "n_pubs_prev"):
        df[c] = df[c].astype(int)
    pg, pse = _growth(df["n_patents_recent"], df["n_patents_prev"], n)
    lg, lse = _growth(df["n_pubs_recent"], df["n_pubs_prev"], n)
    # field growth: all topics combined (literature: distinct targets only, to avoid double counting)
    fp, _ = _growth(df["n_patents_recent"].sum(), df["n_patents_prev"].sum(), n)
    pu = pubs.loc[pubs.index.intersection(pd.Index(pd.unique(tgt)))]
    fl, _ = _growth(pu["recent"].sum(), pu["prev"].sum(), n)
    df["patent_growth"] = pg
    df["pub_growth"] = lg
    pat_post, pat_tau2, _ = eb_shrink(pg - fp, pse, prior_mean=0.0)
    pub_post, pub_tau2, _ = eb_shrink(lg - fl, lse, prior_mean=0.0)
    df["patent_excess_shrunk"] = pat_post
    df["pub_excess_shrunk"] = pub_post
    df["growth_gap"] = pub_post - pat_post
    dens = np.log((df["n_patents_recent"] + 0.5) / (df["n_pubs_recent"] + 0.5))
    df["patents_per_pub_log"] = dens
    df["thinness"] = np.clip(float(np.median(dens)) - dens, -THIN_CLIP, THIN_CLIP)
    df["whitespace_score"] = df["growth_gap"] + density_weight * df["thinness"]
    df.attrs.update({"field_patent_growth": float(fp), "field_pub_growth": float(fl), "patent_tau2": pat_tau2,
                     "pub_tau2": pub_tau2})
    return df.sort_values("whitespace_score", ascending=False)


def patent_counts_by_target(topics: pd.DataFrame, years: pd.Series, by_modality: bool = False) -> pd.DataFrame:
    """Long table: target, [modality], year, n (families mentioning the target)."""
    t = topics[["family_id", "targets", "modality"]].copy()
    t["year"] = years.to_numpy()
    t = t.explode("targets").dropna(subset=["targets"]).rename(columns={"targets": "target"})
    t = t.drop_duplicates(["family_id", "target"])
    keys = ["target", "modality"] if by_modality else ["target"]
    return t.groupby(keys + ["year"]).size().rename("n").reset_index()


def build_whitespace(topics: pd.DataFrame, priority_years: pd.Series, lit: pd.DataFrame, last_year: int, n: int,
                     source: str, by_modality: bool = False, density_weight: float = 0.0,
                     targets: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Contract table (+ diagnostic columns). lit: target, year, n_publications."""
    lit = lit[lit["year"] <= last_year]
    pubs = window_sums(lit, ["target"], "year", "n_publications", last_year, n)
    pc = patent_counts_by_target(topics, priority_years)
    pc = pc[pc["year"] <= last_year]
    pat = window_sums(pc, ["target"], "year", "n", last_year, n)
    if targets is not None:
        pat = pat.reindex(sorted(set(targets) & set(pubs.index)), fill_value=0)
    else:  # targets with literature but no patents still count (maximal white space)
        pat = pat.reindex(sorted(set(pat.index) | set(pubs.index)), fill_value=0)
    out = score_whitespace(pat, pubs, n, density_weight)
    info = {"field_patent_growth": out.attrs["field_patent_growth"], "field_pub_growth": out.attrs["field_pub_growth"],
            "recent_window": [last_year - n + 1, last_year], "previous_window": [last_year - 2 * n + 1, last_year - n]}
    out = out.reset_index().rename(columns={"index": "topic", "target": "topic"})
    out["modality"] = None
    frames = [out]
    if by_modality:
        pcm = patent_counts_by_target(topics, priority_years, by_modality=True)
        pcm = pcm[pcm["year"] <= last_year]
        patm = window_sums(pcm, ["target", "modality"], "year", "n", last_year, n)
        patm = patm[(patm["recent"] + patm["prev"]) >= 5]
        if len(patm):
            om = score_whitespace(patm, pubs, n, density_weight).reset_index().rename(columns={"target": "topic"})
            frames.append(om)
    res = pd.concat(frames, ignore_index=True)
    res["source"] = source
    cols = ["topic", "modality", "n_patents_recent", "n_patents_prev", "n_pubs_recent", "n_pubs_prev", "patent_growth",
            "pub_growth", "whitespace_score", "source", "patent_excess_shrunk", "pub_excess_shrunk", "growth_gap",
            "thinness"]
    res = res[cols]
    res["modality"] = res["modality"].astype(object).where(res["modality"].notna(), None)
    res["_by_mod"] = res["modality"].notna()
    res = res.sort_values(["_by_mod", "whitespace_score"], ascending=[True, False]).drop(columns="_by_mod")
    return res.reset_index(drop=True), info
