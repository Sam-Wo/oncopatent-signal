# 10 - Export (DuckDB + static web data)

_Generated 2026-11-19 22:12_

Dataset **real**, label window **5 years**, data as of 2026-11-08.

Built `oncopatent.duckdb` with 18 tables plus `family_summary` / `export_meta`,
and a static JSON export of 387,355 family pages for hosting the web app without a backend.

- Families: 387,355 (387,355 on the map, 326 clusters)
- Scored: 387,355; labeled: 280,239; tiers: {'0': 266771, '2': 13337, '1': 131}
- Linked families: 19,208 (510,771 links to 126,194 trials /
  64,841 SEC filings)
- ADC families: 2,734
- Missing optional tables: none
- Copied to web: no (set export.copy_to_web=true)

## Static export size

| file | KB |
|---|---|
| meta.json | 1.6 |
| points.json | 22328.7 |
| clusters.json | 1098.6 |
| emerging.json | 1103.7 |
| whitespace.json | 14.7 |
| adc.json | 51.9 |
| search.json | 75679.3 |
| families/*.json | 4176086.1 |

## Most emergent clusters

| rank | cluster | size | growth | top targets |
|---|---|---|---|---|
| 1 | Other modalities (lipid, ionizable) | 334 | 0.492 | TGFB1, CD3, LRG1 |
| 2 | FAP · radioligand (fap, nuclide) | 253 | 0.407 | FAP, ITGAV, ITGB3 |
| 3 | TROP2 (ptk7, govitecan) | 319 | 0.384 | TROP2, PTK7, HER2 |
| 4 | Other modalities (electric field, electrode) | 506 | 0.353 |  |
| 5 | MAPK14 · small molecule (p38, ck2) | 324 | 0.369 | MAPK14, CSNK2A1, CD38 |
| 6 | Other modalities (organoid, culture) | 909 | 0.300 | VEGF-A, STK4, STK3 |
| 7 | Other modalities (segmentation, brain) | 1032 | 0.297 |  |
| 8 | PD-1 · small molecule / other (immune checkpoint, combined) | 237 | 0.289 | PD-1, PD-L1, CTLA-4 |

## Metrics

```json
{
  "dataset": "real",
  "window_years": 5,
  "duckdb": "C:\\Users\\SamWo\\Desktop\\projects\\oncopatent signal\\data\\real\\oncopatent.duckdb",
  "web_export": "C:\\Users\\SamWo\\Desktop\\projects\\oncopatent signal\\artifacts\\real\\web_export",
  "copied_to_web": null,
  "tables_present": [
    "families",
    "family_citations",
    "extractions",
    "trials",
    "sec_filings",
    "company_entities",
    "link_candidate_counts",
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
    "families": 387355,
    "family_citations": 1513346,
    "extractions": 387355,
    "trials": 126194,
    "sec_filings": 64841,
    "company_entities": 436703,
    "link_candidate_counts": 218387,
    "link_candidates": 1379416,
    "links": 510771,
    "labels": 387355,
    "features": 387355,
    "dev_scores": 387355,
    "shap": 17043620,
    "gnn_forecast": 387355,
    "landscape_points": 387355,
    "clusters": 326,
    "neighbors": 3873550,
    "whitespace": 60,
    "family_summary": 387355
  },
  "n_family_files": 387355,
  "seconds": 2100.4
}
```
