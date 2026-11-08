# 10 - Export (DuckDB + static web data)

_Generated 2026-11-08 12:48_

Dataset **synthetic**, label window **5 years**, data as of 2026-11-08.

Built `oncopatent.duckdb` with 17 tables plus `family_summary` / `export_meta`,
and a static JSON export of 5,845 family pages for hosting the web app without a backend.

- Families: 5,845 (5,845 on the map, 75 clusters)
- Scored: 5,845; labeled: 3,832; tiers: {'0': 3254, '2': 359, '1': 219}
- Linked families: 937 (2,811 links to 2,643 trials /
  4,412 SEC filings)
- ADC families: 1,327
- Missing optional tables: none
- Copied to web: C:\Users\SamWo\Desktop\projects\oncopatent signal\web\public\data

## Static export size

| file | KB |
|---|---|
| meta.json | 1.6 |
| points.json | 291.9 |
| clusters.json | 222.0 |
| emerging.json | 227.2 |
| whitespace.json | 13.2 |
| adc.json | 19.7 |
| search.json | 700.1 |
| families/*.json | 59734.7 |

## Most emergent clusters

| rank | cluster | size | growth | top targets |
|---|---|---|---|---|
| 1 | HER3 · ADC (topoisomerase payloads) | 77 | 0.315 | HER3, PD-1 |
| 2 | TIGIT · mAb (dosing, regimens) | 50 | 0.358 | TIGIT, PD-1 |
| 3 | KRAS · vaccine (vaccines, epitopes) | 70 | 0.329 | KRAS, PD-1, HER2 |
| 4 | B7-H3 · ADC (topoisomerase payloads) | 99 | 0.297 | B7-H3, PD-1, PD-L1 |
| 5 | GPRC5D / CD3 · bispecific (myeloma, refractory) | 91 | 0.285 | GPRC5D, CD3, PD-1 |
| 6 | CDH6 · ADC (topoisomerase payloads) | 44 | 0.315 | CDH6, PD-1, LIV-1 |
| 7 | SSTR2 · radioligand (imaging, ligands) | 52 | 0.296 | SSTR2, PD-1 |
| 8 | PSMA · radioligand (imaging, ligands) | 98 | 0.268 | PSMA, DLL3, PD-1 |

## Metrics

```json
{
  "dataset": "synthetic",
  "window_years": 5,
  "duckdb": "C:\\Users\\SamWo\\Desktop\\projects\\oncopatent signal\\data\\synthetic\\oncopatent.duckdb",
  "web_export": "C:\\Users\\SamWo\\Desktop\\projects\\oncopatent signal\\artifacts\\synthetic\\web_export",
  "copied_to_web": "C:\\Users\\SamWo\\Desktop\\projects\\oncopatent signal\\web\\public\\data",
  "tables_present": [
    "families",
    "family_citations",
    "extractions",
    "trials",
    "sec_filings",
    "company_entities",
    "link_candidates",
    "links",
    "labels",
    "features",
    "dev_scores",
    "shap",
    "gnn_forecast",
    "landscape_points",
    "clusters",
    "neighbors",
    "whitespace"
  ],
  "tables_missing": [],
  "row_counts": {
    "families": 5845,
    "family_citations": 26799,
    "extractions": 5845,
    "trials": 2643,
    "sec_filings": 4412,
    "company_entities": 1060,
    "link_candidates": 393817,
    "links": 2811,
    "labels": 5845,
    "features": 5845,
    "dev_scores": 5845,
    "shap": 257180,
    "gnn_forecast": 5845,
    "landscape_points": 5845,
    "clusters": 75,
    "neighbors": 58450,
    "whitespace": 54,
    "family_summary": 5845
  },
  "n_family_files": 5845,
  "seconds": 41.7
}
```
