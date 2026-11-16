"""Ownership changes the patent front page does not show (on-demand stage ``ownership``).

Two public sources feed the linker's party match (docs/linking.md, section 1.5c):

1. **USPTO patent assignments** (Office of the Chief Economist Patent Assignment Dataset). Recorded
   transfers of US patents and applications: company-to-company assignments, mergers and name changes
   (employer assignments from inventors, security interests and releases are dropped). Each transfer
   becomes a dated *later owner* of the family -> ``processed/patent_reassignments.parquet``.
   Sources, first hit wins:
   * ``ownership.uspto.csv_dir`` with the release CSVs (assignment, assignee, assignor, documentid,
     assignment_conveyance; the 2023 release covers 1970-2023, download from data.uspto.gov needs a
     free ODP API key), read with DuckDB;
   * the BigQuery copy ``patents-public-data.uspto_oce_assignment`` (2016 release: transfers recorded
     up to 2016). Our US publication numbers are uploaded to the sandbox (load jobs are free) and
     joined there; the query scans a few GB of the free tier.
2. **Wikidata** company ownership (parent organization P749, has subsidiary P355, owned by P127 within
   the pharma/biotech universe), with start/end dates where present -> extra alias-table rows in
   ``data/aliases/wikidata_affiliations.csv`` (dated edge = ``acquired``, undated = ``subsidiary``).
   The hand-maintained alias table wins: a Wikidata company whose name equals a hand-table name *is*
   that entity, and names that would make two entities ambiguous are dropped.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

from oncopatent.io import write_json, write_parquet, write_report

log = logging.getLogger(__name__)

OCE_DATASET = "patents-public-data.uspto_oce_assignment"
KEEP_CONVEYANCES = ("assignment", "merger", "namechg")
REASSIGNMENT_COLUMNS = ["publication_number", "family_id", "rf_id", "conveyance", "new_owner", "assignors",
                        "event_date", "since_year"]

# ----------------------------------------------------------------------------- USPTO: keys
_PUB = re.compile(r"^US-?(RE|D|PP|H|T)?0*(\d+)-?([A-Z]\d?)$")


def us_doc_keys(pub_numbers) -> pd.DataFrame:
    """Google publication numbers -> USPTO document numbers as the OCE tables write them.

    ``US-8864645-B2`` -> grant ``8864645`` (zero-padded to 7 digits); ``US-2009043149-A1`` -> pre-grant
    publication ``20090043149`` (the serial after the year has 7 digits there, 6 in Google's form).
    Reissues, designs and plant patents are skipped (no oncology program behind them)."""
    rows = []
    for p in dict.fromkeys(str(x) for x in pub_numbers if x):
        m = _PUB.match(p.replace(" ", ""))
        if not m or m.group(1):
            continue
        num, kind = m.group(2), m.group(3)
        if kind.startswith("B") or kind == "A" and len(num) <= 8:
            rows.append((p, num.zfill(7), None))
        elif kind.startswith("A") and len(num) == 10:
            rows.append((p, None, num[:4] + "0" + num[4:]))
        elif kind.startswith("A") and len(num) == 11:
            rows.append((p, None, num))
    return pd.DataFrame(rows, columns=["publication_number", "grant_doc", "pgpub_doc"])


def reassignment_sql(keys: str, docs: str, conv: str, asg: str, ee: str, assignor: str) -> str:
    """One row per (publication, recorded transfer, new owner). Table references are parameters so the
    same query runs on BigQuery and on the release CSVs in DuckDB."""
    convs = ", ".join(f"'{c}'" for c in KEEP_CONVEYANCES)
    return f"""
WITH k AS (SELECT publication_number, grant_doc, pgpub_doc FROM {keys}),
hits AS (
  SELECT k.publication_number, CAST(d.rf_id AS STRING) AS rf_id FROM {docs} d JOIN k ON d.grant_doc_num = k.grant_doc
  UNION DISTINCT
  SELECT k.publication_number, CAST(d.rf_id AS STRING) AS rf_id FROM {docs} d JOIN k ON d.pgpub_doc_num = k.pgpub_doc
),
c AS (SELECT CAST(rf_id AS STRING) AS rf_id, convey_ty FROM {conv}
      WHERE CAST(employer_assign AS STRING) = '0' AND convey_ty IN ({convs})),
a AS (SELECT CAST(rf_id AS STRING) AS rf_id, CAST(record_dt AS STRING) AS record_dt FROM {asg}),
o AS (SELECT CAST(rf_id AS STRING) AS rf_id, MIN(CAST(exec_dt AS STRING)) AS exec_dt,
             STRING_AGG(DISTINCT or_name, ' | ') AS assignors FROM {assignor} GROUP BY 1),
e AS (SELECT DISTINCT CAST(rf_id AS STRING) AS rf_id, ee_name FROM {ee})
SELECT hits.publication_number, hits.rf_id, c.convey_ty AS conveyance, e.ee_name AS new_owner,
       o.assignors, COALESCE(o.exec_dt, a.record_dt) AS event_date
FROM hits JOIN c USING (rf_id) JOIN e USING (rf_id) LEFT JOIN a USING (rf_id) LEFT JOIN o USING (rf_id)
"""


def _keys_for(paths, extra_pubs=()) -> pd.DataFrame:
    pubs = pd.read_parquet(paths.publications, columns=["publication_number", "country_code"])
    pubs = pubs.loc[pubs["country_code"] == "US", "publication_number"].tolist()
    return us_doc_keys(list(pubs) + list(extra_pubs))


def fetch_bigquery(cfg, keys: pd.DataFrame) -> pd.DataFrame:
    from oncopatent.ingest.bigquery import _client, run_guarded

    client, bigquery = _client(cfg)
    oc = cfg.get("ownership", {}) or {}
    keys_table = oc.get("uspto", {}).get("keys_table", "oncopatent-signal.oncopatent.us_doc_keys")
    job = client.load_table_from_dataframe(  # load jobs are free (sandbox: table expires with the dataset default)
        keys, keys_table, job_config=bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE"))
    job.result()
    log.info("uploaded %d US document keys -> %s", len(keys), keys_table)
    t = lambda n: f"`{OCE_DATASET}.{n}`"  # noqa: E731
    sql = reassignment_sql(f"`{keys_table}`", t("documentid"), t("assignment_conveyance"), t("assignment"),
                           t("assignee"), t("assignor"))
    q = run_guarded(cfg, sql, label="uspto_reassignments (OCE 2016 release)")
    return q.result().to_dataframe(create_bqstorage_client=False)


def fetch_csv(csv_dir: Path, keys: pd.DataFrame) -> pd.DataFrame:
    import duckdb

    con = duckdb.connect()
    con.register("k", keys)

    def t(name):
        f = csv_dir / f"{name}.csv"
        if not f.exists():
            raise FileNotFoundError(f)
        return f"read_csv('{f.as_posix()}', all_varchar=true, header=true)"

    sql = reassignment_sql("k", t("documentid"), t("assignment_conveyance"), t("assignment"), t("assignee"),
                           t("assignor")).replace("AS STRING", "AS VARCHAR")
    return con.execute(sql).df()


def tidy_reassignments(raw: pd.DataFrame, pub_family: pd.Series) -> pd.DataFrame:
    """Raw query rows -> REASSIGNMENT_COLUMNS: family ids attached, dates parsed, empty names dropped."""
    df = raw.copy()
    df["new_owner"] = df["new_owner"].astype(str).str.strip()
    df = df[df["new_owner"].ne("") & df["new_owner"].ne("None")]
    df["family_id"] = df["publication_number"].map(pub_family)
    df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce")
    df["since_year"] = df["event_date"].dt.year.astype("Int64")
    df["assignors"] = df["assignors"].fillna("").apply(lambda s: [x.strip() for x in str(s).split(" | ") if x.strip()])
    df = df.dropna(subset=["family_id", "since_year"])
    return df[REASSIGNMENT_COLUMNS].sort_values(["family_id", "event_date", "new_owner"]).reset_index(drop=True)


def gold_publications(cfg) -> list[str]:
    from oncopatent.paths import Paths

    gp = Paths(type(cfg)({**cfg, "project": {**cfg["project"], "dataset": "real"}})).gold / "gold_patents.jsonl"
    if not gp.exists():
        return []
    with open(gp, encoding="utf-8") as fh:
        return [json.loads(line)["publication_number"] for line in fh if line.strip()]


def _dashed(p: str) -> str:
    """US9808537B2 -> US-9808537-B2 (gold file form -> Google form)."""
    m = re.match(r"^([A-Z]{2})(\w+?)([A-Z]\d?)$", p)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m and "-" not in p else p


def run_uspto(cfg, paths) -> dict:
    oc = (cfg.get("ownership", {}) or {}).get("uspto", {}) or {}
    gold = gold_publications(cfg)
    keys = _keys_for(paths, [_dashed(p) for p in gold])
    pubs = pd.read_parquet(paths.publications, columns=["publication_number", "family_id"])
    pub_family = pubs.set_index("publication_number")["family_id"].astype(str)
    # gold patents are scored with family_id = their publication number as written in the gold file
    pub_family = pd.concat([pub_family, pd.Series({_dashed(p): p for p in gold})])
    pub_family = pub_family[~pub_family.index.duplicated(keep="first")]
    csv_dir = Path(oc.get("csv_dir") or (paths.raw / "uspto_assignment"))
    if (csv_dir / "documentid.csv").exists():
        raw, source = fetch_csv(csv_dir, keys), f"USPTO release CSVs ({csv_dir.name})"
    else:
        raw, source = fetch_bigquery(cfg, keys), f"BigQuery {OCE_DATASET} (2016 release)"
    raw_path = paths.raw / "uspto_reassignments_raw.parquet"
    write_parquet(raw, raw_path)
    out = tidy_reassignments(raw, pub_family)
    # gold rows also get their own (publication-number) family id
    gold_rows = out[out["publication_number"].isin([_dashed(p) for p in gold])].copy()
    gold_rows["family_id"] = gold_rows["publication_number"].str.replace("-", "", regex=False)
    out = pd.concat([out, gold_rows]).drop_duplicates(["family_id", "rf_id", "new_owner"]).reset_index(drop=True)
    write_parquet(out, paths.patent_reassignments)
    m = {"source": source, "n_us_keys": len(keys), "n_raw_rows": len(raw), "n_rows": len(out),
         "n_families": int(out["family_id"].nunique()), "by_conveyance": out["conveyance"].value_counts().to_dict(),
         "max_year": int(out["since_year"].max()) if len(out) else None}
    log.info("USPTO reassignments: %s", m)
    return m


# ----------------------------------------------------------------------------- Wikidata
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
UNIVERSE_SPARQL = """SELECT DISTINCT ?c WHERE {
  { VALUES ?ind { wd:Q507443 wd:Q7108 } ?c wdt:P452 ?ind }
  UNION { VALUES ?cls { wd:Q19644607 wd:Q90298876 wd:Q131784011 } ?c wdt:P31/wdt:P279* ?cls } }"""
# one simple query per property and direction (a UNION of all four times out on the public endpoint)
EDGE_QUERIES = {  # name -> (pattern with ?x = a universe item, ?child / ?parent bound by it)
    "P749": "?x p:P749 ?st . ?st ps:P749 ?parent . BIND(?x AS ?child)",
    "P127": "?x p:P127 ?st . ?st ps:P127 ?parent . BIND(?x AS ?child)",
    "P355": "?x p:P355 ?st . ?st ps:P355 ?child . BIND(?x AS ?parent)",
    "P749in": "?child p:P749 ?st . ?st ps:P749 ?x . BIND(?x AS ?parent)",
}
EDGES_SPARQL = """SELECT ?child ?parent ?start ?end WHERE {
  VALUES ?x { %s } %s
  OPTIONAL { ?st pq:P580 ?start } OPTIONAL { ?st pq:P582 ?end } }"""
DATES_SPARQL = """SELECT ?c ?val WHERE {
  VALUES ?c { %s } { ?c wdt:P576 ?val } UNION { ?c wdt:P2669 ?val } }"""
NAMES_SPARQL = """SELECT ?c ?name ?kind WHERE {
  VALUES ?c { %s }
  { ?c rdfs:label ?name . FILTER(LANG(?name) IN ("en", "mul")) BIND("label" AS ?kind) }
  UNION { ?c skos:altLabel ?name . FILTER(LANG(?name) IN ("en", "mul")) BIND("alt" AS ?kind) }
  UNION { ?c wdt:P1448 ?name . BIND("official" AS ?kind) } }"""


class WikidataClient:
    """SPARQL GET with an on-disk cache (one JSON per query) and polite pacing."""

    def __init__(self, cache_dir: Path, user_agent: str, min_interval_s: float = 1.0, offline: bool = False):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ua, self.min_interval_s, self.offline = user_agent, float(min_interval_s), offline
        self._last = 0.0
        self.n_requests = 0

    def query(self, sparql: str) -> list[dict]:
        import hashlib

        f = self.cache_dir / (hashlib.sha1(sparql.encode()).hexdigest()[:20] + ".json")
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        if self.offline:
            raise RuntimeError(f"Wikidata query not cached and offline: {f.name}")
        import requests

        for attempt in range(4):
            wait = self.min_interval_s - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.n_requests += 1
            r = requests.get(WIKIDATA_SPARQL, params={"query": sparql}, timeout=180,
                             headers={"User-Agent": self.ua, "Accept": "application/sparql-results+json"})
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(float(r.headers.get("Retry-After", 5 * (attempt + 1))))
                continue
            r.raise_for_status()
            rows = [{k: v["value"] for k, v in b.items()} for b in r.json()["results"]["bindings"]]
            f.write_text(json.dumps(rows), encoding="utf-8")
            return rows
        raise RuntimeError("Wikidata SPARQL kept failing")


def _qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def _year(s) -> int | None:
    m = re.match(r"^\+?(\d{4})-", str(s or ""))
    return int(m.group(1)) if m else None


def fetch_wikidata(client: WikidataClient, batch: int = 150) -> tuple[pd.DataFrame, pd.DataFrame, set, dict]:
    """(edges child/parent/prop/start/end, names qid/name/kind, pharma universe qids,
    {qid: year the organisation was dissolved / discontinued})."""
    universe = sorted({_qid(r["c"]) for r in client.query(UNIVERSE_SPARQL)})
    edges = []
    for i in range(0, len(universe), batch):
        vals = " ".join(f"wd:{q}" for q in universe[i:i + batch])
        for prop, pattern in EDGE_QUERIES.items():
            edges += [{**r, "prop": prop[:4]} for r in client.query(EDGES_SPARQL % (vals, pattern))]
    e = pd.DataFrame([{"child": _qid(r["child"]), "parent": _qid(r["parent"]), "prop": r["prop"],
                       "start": _year(r.get("start")), "end": _year(r.get("end"))} for r in edges
                      if r["child"].startswith("http://www.wikidata.org/entity/Q")
                      and r["parent"].startswith("http://www.wikidata.org/entity/Q")])
    if e.empty:
        return e, pd.DataFrame(columns=["qid", "name", "kind"]), set(universe), {}
    nodes = sorted(set(e["child"]) | set(e["parent"]))
    names, dates = [], []
    for i in range(0, len(nodes), batch):
        vals = " ".join(f"wd:{q}" for q in nodes[i:i + batch])
        names += client.query(NAMES_SPARQL % vals)
        dates += client.query(DATES_SPARQL % vals)
    n = pd.DataFrame([{"qid": _qid(r["c"]), "name": r["name"], "kind": r["kind"]} for r in names])
    ended: dict[str, int] = {}
    for r in dates:
        y = _year(r.get("val"))
        if y is not None:
            q = _qid(r["c"])
            ended[q] = min(y, ended.get(q, y))
    return e, n, set(universe), ended


GENERIC_TOKENS = {"PHARMA", "PHARMACEUTICAL", "THERAPEUTIC", "BIO", "BIOTECH", "GROUP", "HOLDING", "INTERNATIONAL",
                  "LABORATORY", "RESEARCH", "HEALTHCARE", "HEALTH", "SCIENCE", "MEDICAL", "COMPANY", "AND", "USA",
                  "EUROPE", "GLOBAL", "INSTITUTE", "FOUNDATION", "UNIVERSITY", "CENTER", "NATIONAL"}


def wikidata_alias_rows(edges: pd.DataFrame, names: pd.DataFrame, universe: set, hand: pd.DataFrame,
                        ended: dict | None = None, min_key_len: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Alias-table rows (identity + edges) from Wikidata, reconciled with the hand table.

    * owned-by (P127) edges count only inside the pharma/biotech universe (owners are otherwise often
      investors); parent/subsidiary edges count when either side is in it;
    * a node whose name matches a hand-table identity name (normalised) becomes that hand entity;
      nodes linked by an edge that share a normalised name are one entity (country affiliates);
    * a normalised name claimed by two different entities is dropped from both (never ambiguous);
    * a dated edge is ``acquired`` (``since_year`` = start); an end date becomes ``until_year`` (divestiture);
    * an undated edge is a ``subsidiary`` (valid at any date) only when child and parent share a name
      token (country affiliates: "Pfizer Ireland", "MSD Finland"). An undated edge to an independently
      named company is an acquisition of unknown date: it becomes ``acquired`` from the year the child
      was dissolved when Wikidata has one, and is otherwise left out (returned for review) - an
      always-valid edge would link the acquirer's pre-deal trials to the target's patents.

    Returns (alias rows, undated edges left out)."""
    from oncopatent.link.entities import EDGE_RELATIONS, IDENTITY_RELATIONS, core_name, normalize_name

    e = edges.copy()
    if e.empty:
        return pd.DataFrame(columns=["alias", "entity_id", "entity_name", "relation", "since_year", "until_year", "note"])
    e = e[(e["prop"] != "P127") | (e["child"].isin(universe) & e["parent"].isin(universe))]
    e = e[e["child"] != e["parent"]]
    e = e.drop_duplicates(["child", "parent", "start", "end"])
    # an undated statement duplicating a dated one adds nothing
    dated = set(zip(e.loc[e["start"].notna(), "child"], e.loc[e["start"].notna(), "parent"]))
    e = e[e["start"].notna() | ~pd.Series([(c, p) in dated for c, p in zip(e["child"], e["parent"])], index=e.index)]
    ended = ended or {}
    # usable names: normalised and core key >= min_key_len characters, and alternative / official names
    # must share a word with the company's label - "California Life Company" (Calico) would otherwise claim
    # every name whose core is CALIFORNIA, "INC Research" (Syneos) every name whose core is INC
    rank = {"label": 0, "official": 1, "alt": 2}  # keep the label when an alias has the same key
    cn = names.assign(key=names["name"].map(normalize_name), core=names["name"].map(core_name),
                      _r=names["kind"].map(rank)).sort_values(["qid", "_r"], kind="stable")
    cn = cn[(cn["key"].str.len() >= min_key_len) & (cn["core"].str.len() >= min_key_len)].drop_duplicates(["qid", "key"])
    lab = cn[cn["kind"] == "label"].groupby("qid")["core"].apply(lambda cs: {t for c in cs for t in c.split()})
    cn = cn[(cn["kind"] == "label") | pd.Series([bool(set(c.split()) & lab.get(q, set()))
                                                  for q, c in zip(cn["qid"], cn["core"])], index=cn.index)]
    nm = cn[cn["qid"].isin(set(e["child"]) | set(e["parent"]))].copy()  # only companies in a kept edge

    hand_ident = hand[hand["relation"].isin(IDENTITY_RELATIONS)]
    hand_key = defaultdict(set)
    for a, eid in zip(hand_ident["alias"], hand_ident["entity_id"]):
        hand_key[normalize_name(a)].add(eid)
    for a, eid in zip(hand["entity_name"].dropna(), hand.loc[hand["entity_name"].notna(), "entity_id"]):
        hand_key[normalize_name(a)].add(eid)

    # union-find over nodes: hand matches and same-name nodes joined by an edge
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        # a hand entity is always the root
        if rb.startswith("H:"):
            ra, rb = rb, ra
        if ra.startswith("H:") and rb.startswith("H:"):
            return  # two hand entities are never merged
        parent[rb] = ra

    keys_of: dict[str, set] = defaultdict(set)  # normalised and core keys: "Novartis Pharma AG" joins Novartis
    for q, k, c in zip(nm["qid"], nm["key"], nm["core"]):
        keys_of[q].update((k, c))
    for c, p in zip(e["child"], e["parent"]):
        if keys_of.get(c, set()) & keys_of.get(p, set()):
            union(p, c)
    # a name only maps a company onto a hand entity when no other (unconnected) Wikidata company uses
    # it: "Merck" names both Merck & Co. and Merck KGaA
    # (counted over every fetched company, also those outside the kept edges)
    roots_per_key = cn.assign(root=cn["qid"].map(find)).groupby("key")["root"].nunique()
    for q, k in zip(nm["qid"], nm["key"]):
        hs = hand_key.get(k, set())
        if len(hs) == 1 and roots_per_key.get(k, 0) == 1:
            union(f"H:{next(iter(hs))}", q)

    def ent(q):
        r = find(q)
        return r[2:] if r.startswith("H:") else f"wd:{r}"

    nm["entity_id"] = nm["qid"].map(ent)
    # drop names claimed by two entities (here or in the hand table)
    owners = nm.groupby("key")["entity_id"].apply(set)
    for k, hs in hand_key.items():
        if k in owners.index:
            owners[k] = owners[k] | hs
    bad = set(owners[owners.map(len) > 1].index)
    nm = nm[~nm["key"].isin(bad)]
    # a Wikidata name must not take a hand entity's core key ("Novartis Pharma GmbH" resolves to novartis
    # through its core NOVARTIS; another entity holding that core key would make it ambiguous)
    hand_core = defaultdict(set)
    for k, hs in hand_key.items():
        for h in hs:
            hand_core[core_name(k)].add(h)
    nm = nm[[not (hand_core.get(c) and eid not in hand_core[c]) for c, eid in zip(nm["core"], nm["entity_id"])]]
    label = (nm.sort_values("kind", key=lambda s: s.map({"label": 0, "official": 1, "alt": 2}))
             .drop_duplicates("qid").set_index("qid")["name"])
    ent_name = {}
    for q, n in label.items():
        ent_name.setdefault(ent(q), n)
    hand_name = hand.dropna(subset=["entity_name"]).drop_duplicates("entity_id").set_index("entity_id")["entity_name"]
    for eid, n in hand_name.items():
        ent_name[eid] = n

    # name tokens per entity (all names, all sources) for the shared-name test
    ent_tokens: dict[str, set] = defaultdict(set)
    for q, k in zip(names["qid"], names["name"].map(normalize_name)):
        ent_tokens[ent(q)].update(t for t in k.split() if len(t) >= 3 and t not in GENERIC_TOKENS)
    for a, eid in zip(hand["alias"], hand["entity_id"]):
        if hand.loc[hand["alias"] == a, "relation"].isin(IDENTITY_RELATIONS).any():
            ent_tokens[eid].update(t for t in normalize_name(a).split() if len(t) >= 3 and t not in GENERIC_TOKENS)

    hand_edges = {(core_name(a), eid) for a, eid, rel in zip(hand["alias"], hand["entity_id"], hand["relation"])
                  if rel in EDGE_RELATIONS}
    rows, review = [], []
    for r in nm.drop_duplicates(["entity_id", "key"]).itertuples():
        if r.entity_id.startswith("wd:"):  # hand entities keep their own identity rows
            rows.append((r.name, r.entity_id, ent_name.get(r.entity_id, r.name), "self", None, None, f"wikidata {r.qid}"))
    for c, p, s, u, prop in zip(e["child"], e["parent"], e["start"], e["end"], e["prop"]):
        ce, pe = ent(c), ent(p)
        if ce == pe or c not in label.index:
            continue
        pname = ent_name.get(pe, label.get(p, pe))
        until = int(u) if u is not None and pd.notna(u) else None
        note = f"wikidata {c} {prop} {p}"
        if s is not None and pd.notna(s):
            rows.append((label[c], pe, pname, "acquired", int(s), until, note))
        elif ent_tokens.get(ce, set()) & ent_tokens.get(pe, set()):
            rows.append((label[c], pe, pname, "subsidiary", None, until, note))
        elif c in ended:
            rows.append((label[c], pe, pname, "acquired", int(ended[c]), until, note + " (since = child dissolved)"))
        elif (core_name(label[c]), pe) not in hand_edges:  # already dated by hand
            review.append((label[c], pe, pname, c, p, prop))
    cols = ["alias", "entity_id", "entity_name", "relation", "since_year", "until_year", "note"]
    out = pd.DataFrame(rows, columns=cols)
    out["since_year"] = out["since_year"].astype("Int64")
    out["until_year"] = out["until_year"].astype("Int64")
    out = out.drop_duplicates(["alias", "entity_id", "relation", "since_year"]).reset_index(drop=True)
    rev = pd.DataFrame(review, columns=["alias", "entity_id", "entity_name", "child_qid", "parent_qid", "prop"])
    rev["parent_is_hand_entity"] = ~rev["entity_id"].str.startswith("wd:")
    return out, rev.sort_values(["parent_is_hand_entity", "entity_name"], ascending=[False, True]).reset_index(drop=True)


def run_wikidata(cfg, paths) -> dict:
    from oncopatent.link.entities import load_alias_table

    wc = (cfg.get("ownership", {}) or {}).get("wikidata", {}) or {}
    client = WikidataClient(paths.cache / "wikidata", str(wc.get("user_agent", "research-script/0.1 (python-requests)")),
                            float(wc.get("min_interval_s", 1.0)), offline=bool(wc.get("offline", False)))
    edges, names, universe, ended = fetch_wikidata(client)
    hand = load_alias_table(paths.aliases_file)
    rows, review = wikidata_alias_rows(edges, names, universe, hand, ended)
    out = Path(wc.get("out_file") or paths.aliases_file.with_name("wikidata_affiliations.csv"))
    rows.to_csv(out, index=False)
    review.to_csv(out.with_name("wikidata_undated_review.csv"), index=False)
    m = {"n_universe": len(universe), "n_edges_raw": len(edges), "n_rows": len(rows),
         "by_relation": rows["relation"].value_counts().to_dict(),
         "n_entities": int(rows["entity_id"].nunique()),
         "n_edges_into_hand_entities": int(((rows["relation"] != "self") & ~rows["entity_id"].str.startswith("wd:")).sum())
         if len(rows) else 0, "http_requests": client.n_requests, "out_file": out.name,
         "n_undated_left_out": len(review), "n_undated_left_out_into_hand": int(review["parent_is_hand_entity"].sum())}
    log.info("Wikidata affiliations: %s", m)
    return m


# ----------------------------------------------------------------------------- stage
def run(cfg) -> dict:
    paths = cfg.paths.ensure()
    oc = cfg.get("ownership", {}) or {}
    which = oc.get("sources", ["uspto", "wikidata"])
    mpath = paths.stage_artifacts("ingest") / "ownership_metrics.json"
    metrics: dict = {"dataset": cfg.dataset}
    if mpath.exists():  # running one source keeps the other's last metrics
        metrics.update({k: v for k, v in json.loads(mpath.read_text(encoding="utf-8")).items() if k in ("uspto", "wikidata")})
    if cfg.is_synthetic:
        log.info("ownership: synthetic dataset has no public ownership sources - nothing to do")
        return metrics
    if "wikidata" in which:
        metrics["wikidata"] = run_wikidata(cfg, paths)
    if "uspto" in which:
        metrics["uspto"] = run_uspto(cfg, paths)
    write_json(metrics, mpath)
    write_report(paths.report("01b_ownership.md"), "Ownership changes (USPTO assignments, Wikidata)", _report(metrics),
                 metrics)
    return metrics


def _report(m: dict) -> str:
    parts = []
    if "uspto" in m:
        u = m["uspto"]
        conv = "\n".join(f"| {k} | {v:,} |" for k, v in u["by_conveyance"].items())
        parts.append(f"""## USPTO recorded transfers

Source: {u['source']}. {u['n_us_keys']:,} US publications looked up; {u['n_rows']:,} transfers
(company assignments, mergers, name changes) on **{u['n_families']:,} families**, latest recorded year {u['max_year']}.

| conveyance | rows |
|---|---|
{conv}

A transfer makes the new owner a party of the family from the transfer year on (relation `assigned`).""")
    if "wikidata" in m:
        w = m["wikidata"]
        rel = "\n".join(f"| {k} | {v:,} |" for k, v in w["by_relation"].items())
        parts.append(f"""## Wikidata company ownership

{w['n_universe']:,} pharma/biotech organisations, {w['n_edges_raw']:,} raw ownership statements ->
{w['n_rows']:,} alias-table rows ({w['n_entities']:,} entities) in `data/aliases/{w['out_file']}`;
{w['n_edges_into_hand_entities']:,} edges point into hand-curated entities.

| relation | rows |
|---|---|
{rel}

Dated edges are acquisitions (valid from the start year). Undated edges are subsidiaries (always valid)
only when child and parent share a name; otherwise the dissolution year of the child dates them, and
{w['n_undated_left_out']:,} undated acquisitions without any date ({w['n_undated_left_out_into_hand']:,} into
hand-curated companies) are left out and listed in `data/aliases/wikidata_undated_review.csv` - add the
deal year to the hand table to use one.""")
    return "\n\n".join(parts)
