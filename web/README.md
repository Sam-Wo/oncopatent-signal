# OncoPatent Signal: web app

Next.js (App Router, TypeScript) front end for OncoPatent Signal. It has six pages:

| Route | What it shows |
|---|---|
| `/` | **Landscape map**: every patent family as a WebGL point (deck.gl `ScatterplotLayer` + `OrthographicView`). Colour by cluster, modality or development score; search by target / assignee / drug code; filter by year, modality, score and cluster; hover tooltip; click to open the patent page. URL state: `?q=HER2&cluster=3&modality=adc&color=score`. |
| `/patent/[id]` | **Patent page**: extracted facts, linked trials and SEC filings with confidence and a per-component breakdown, development score with a SHAP waterfall, citation forecast, nearest neighbours and the tier label. |
| `/emerging` | Clusters ranked by emergence, with yearly filing sparklines and the GNN citation forecast. |
| `/whitespace` | Patent growth vs literature growth scatter, plus a sortable table. |
| `/adc` | ADC showcase: payload × target and linker × payload heatmaps, payload/linker breakdowns, filings by year, top ADC families, ADC clusters and the map filtered to ADCs. |
| `/about` | Methods summary, build info and the disclaimer. |

Every page has the disclaimer from `config.yaml` (`web.disclaimer`) in the footer. A **SYNTHETIC DATA** banner appears whenever the dataset is not `real`.
Outbound links to Google Patents, ClinicalTrials.gov and EDGAR are rendered only for the `real` dataset.

## Data modes

All data access goes through one module, `lib/data.ts`. The API and the static export return
identical JSON (both are produced by `src/oncopatent/export/store.py`), so switching modes needs no code changes.

| Mode | Where data comes from | Use it for |
|---|---|---|
| `api` (default for `npm run dev` / `build`) | FastAPI backend at `NEXT_PUBLIC_API_URL` | local development, a live deployment |
| `static` | `/data/*.json` written by the export stage | hosting the whole site on any static host (no backend) |

### API mode

```bash
# 1. build the DuckDB (and static JSON) from processed parquet
python -m oncopatent run export                      # dataset from config.yaml
#    ...or use the small fixture world (no pipeline needed):
python scripts/make_fixtures.py --export --copy-to-web

# 2. start the API (reads cfg.paths.duckdb read-only, copies it into memory)
ONCO__PROJECT__DATASET=fixture python -m uvicorn oncopatent.api.app:app --port 8000

# 3. start the web app
cd web
npm install
npm run dev            # http://localhost:3000, NEXT_PUBLIC_DATA_MODE=api
```

The API copies the database into memory and reloads it when the file changes, so you can re-run
`python -m oncopatent run export` while it is running.

Endpoints: `/api/meta`, `/api/points` (`year_min`, `year_max`, `modality=adc,mab`, `cluster=1,2`, `min_score`),
`/api/search?q=`, `/api/families/{family_id}`, `/api/clusters`, `/api/emerging`, `/api/whitespace`, `/api/adc`,
`/api/health`. Interactive docs are at `http://localhost:8000/docs`.

### Static mode

```bash
# 1. export and copy the JSON into web/public/data
python -m oncopatent run export --set export.copy_to_web=true
#    (fixture: python scripts/make_fixtures.py --export --copy-to-web)

# 2. build the static site (next build with output: "export") -> web/out/
cd web
npm run build:static

# 3. preview locally
npm run serve:static   # http://localhost:3001
```

`web/out/` can be uploaded to any static host (GitHub Pages, Netlify, S3, Cloudflare Pages).
In static mode, filtering and search run in the browser (`search.json` holds a compact index, and target aliases
are normalised the same way as `oncopatent.vocab.normalize_target`).

By default one HTML shell is pre-rendered per family. For large datasets, set `STATIC_PATENT_PAGES=<n>`
to pre-render only the n highest-scored families. Static hosts serve `404.html` for the others, and that page
renders the patent client-side from `data/families/{id}.json`. (The HTTP status is still 404, so prefer a full
build if search-engine indexing of patent pages matters.)

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `NEXT_PUBLIC_DATA_MODE` | `api` (set by the npm scripts) | `api` or `static` |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | backend base URL (API mode) |
| `NEXT_PUBLIC_STATIC_DATA_URL` | `${NEXT_PUBLIC_BASE_PATH}/data` | where the static JSON lives (e.g. a CDN) |
| `NEXT_PUBLIC_BASE_PATH` | empty | serve the site under a sub-path, e.g. `/oncopatent` for GitHub Pages |
| `NEXT_PUBLIC_DISCLAIMER` | read from `../config.yaml` at build time | override the footer disclaimer |
| `STATIC_PATENT_PAGES` | all | number of patent pages to pre-render in static builds |

Backend-side (Python): `ONCO__PROJECT__DATASET`, `ONCO__LABELS__WINDOW_YEARS` (any config key, via `load_config`),
`ONCO_API_DUCKDB` (explicit database path), `ONCO_API_CORS_ORIGINS` (extra comma-separated origins; localhost on any
port is always allowed), `ONCO_API_IN_MEMORY=0` (open the file read-only instead of copying it into memory).

`npm run dev` / `build` / `build:static` set `NEXT_PUBLIC_DATA_MODE` through `scripts/with-mode.mjs`
(a cross-platform helper, so no `cross-env` dependency). An explicitly exported value wins.

## Layout

```
app/                 routes (layout, globals.css, one folder per page)
components/          DeckMap (deck.gl), MapExplorer, PatentView, charts (hand-written SVG), shell
lib/data.ts          the single data-access layer (api | static)
lib/types.ts         JSON contracts shared with src/oncopatent/export/store.py
scripts/             with-mode.mjs (env helper), serve-static.mjs (preview server)
public/data/         static export (generated; git-ignored)
```

Dependencies are pinned to exact versions: `next`, `react`, `react-dom`, `@deck.gl/core`, `@deck.gl/layers` (plus TypeScript types).
There is no UI kit or chart library: styling is plain CSS with tokens, and the charts are hand-written SVG.
