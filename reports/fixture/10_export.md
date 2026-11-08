# 10 - Export (DuckDB + static web data)

_Generated 2026-11-08 11:49_

Dataset **fixture**, label window **5 years**, data as of 2026-11-08.

Built `oncopatent.duckdb` with 17 tables plus `family_summary` / `export_meta`,
and a static JSON export of 2,000 family pages for hosting the web app without a backend.

- Families: 2,000 (2,000 on the map, 18 clusters)
- Scored: 2,000; labeled: 1,408; tiers: {'0': 1033, '2': 347, '1': 28}
- Linked families: 722 (1,248 links to 616 trials /
  198 SEC filings)
- ADC families: 379
- Missing optional tables: none
- Copied to web: C:\Users\SamWo\Desktop\projects\oncopatent signal\web\public\data

## Static export size

| file | KB |
|---|---|
| meta.json | 1.6 |
| points.json | 93.4 |
| clusters.json | 41.2 |
| emerging.json | 46.4 |
| whitespace.json | 23.8 |
| adc.json | 14.5 |
| search.json | 237.6 |
| families/*.json | 13628.0 |

## Most emergent clusters

| rank | cluster | size | growth | top targets |
|---|---|---|---|---|
| 1 | PSMA & SSTR2 radioligands | 91 | 1.905 | SSTR2, PSMA |
| 2 | KRAS inhibitors | 135 | 1.485 | KRAS |
| 3 | T-cell engaging bispecifics | 98 | 1.417 | CD3, DLL3, CD20 |
| 4 | Next-gen ADC targets (B7-H3, CLDN18.2, CDH6) | 95 | 1.207 | B7-H3, LIV-1, Claudin 18.2 |
| 5 | TROP2 & Nectin-4 ADCs | 111 | 1.034 | TROP2, Nectin-4 |
| 6 | Neoantigen & cancer vaccines | 96 | 0.704 | KRAS, PD-L1, MUC1 |
| 7 | TIGIT, LAG-3 & TIM-3 immunotherapy | 77 | 0.632 | TIM-3, TIGIT, LAG-3 |
| 8 | Oligonucleotide & RNA therapeutics | 64 | 0.467 | KRAS, VEGF-A, BCL2 |

## Metrics

```json
{
  "dataset": "fixture",
  "window_years": 5,
  "duckdb": "C:\\Users\\SamWo\\Desktop\\projects\\oncopatent signal\\data\\fixture\\oncopatent.duckdb",
  "web_export": "C:\\Users\\SamWo\\Desktop\\projects\\oncopatent signal\\artifacts\\fixture\\web_export",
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
    "families": 2000,
    "family_citations": 5876,
    "extractions": 2000,
    "trials": 616,
    "sec_filings": 198,
    "company_entities": 28,
    "link_candidates": 1501,
    "links": 1248,
    "labels": 2000,
    "features": 2000,
    "dev_scores": 2000,
    "shap": 24000,
    "gnn_forecast": 2000,
    "landscape_points": 2000,
    "clusters": 18,
    "neighbors": 20000,
    "whitespace": 94,
    "family_summary": 2000
  },
  "n_family_files": 2000,
  "seconds": 20.9
}
```
