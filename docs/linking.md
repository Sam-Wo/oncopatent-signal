# Linking engine (Milestone 3)

Patents rarely name the drug they protect, so linking a patent family to its clinical trials and SEC
disclosures is a matching problem in its own right. This note covers the method, how licensing and
acquisitions are handled, the evaluation design and the known limitations. The numbers come from
`reports/synthetic/03_linking.md` (synthetic world) and `reports/real/03_linking_gold.md` (real gold set).

```
python -m oncopatent run link                 # synthetic: local sources + seed alias table + evaluation
python -m oncopatent run link --set project.dataset=real   # bulk CT.gov + lean EDGAR, data/aliases/company_aliases.csv
python -m oncopatent run extract_trials --set project.dataset=real --set extract.trials.extractor=llm  # trial targets (§1.5b), then link again
python -m oncopatent run ownership --set project.dataset=real   # USPTO transfers + Wikidata ownership (§1.5c), then link again
python -m oncopatent.link.gold                # real gold-set evaluation (live, cached)
python -m oncopatent.link.gold --retrieval bulk   # same, with the corpus-scale retrieval of the real stage
python -m oncopatent.link.gold --offline      # same, replayed from data/real/cache/ only
```

Code: `src/oncopatent/link/`

| module | role |
|---|---|
| `sources.py` | `LocalTrialSource`, `LocalSECSource`, `CTGovSource` (API v2), `EdgarFTSSource`; normalisers into the `trials` / `sec_filings` contracts |
| `entities.py` | company-name normalisation, alias table, fuzzy matching, affiliation graph, `company_entities` |
| `engine.py` | family features, record programs, blocked candidate generation, component scores, logistic confidence, weight fitting |
| `live.py` | per-family candidate retrieval from the live registries (gold-set scale) |
| `bulk.py` | corpus-scale retrieval: every oncology CT.gov study once + lean EDGAR pass (real stage default) |
| `evaluate.py` | synthetic evaluation (truth tables are read only here) |
| `gold.py` | real gold-set evaluation (`python -m oncopatent.link.gold`) |
| `stage.py` | `run(cfg)` |

## 1. Method

### 1.1 Records

Trials and SEC filings go through one interface. Live sources cache every response on disk under
`data/{ds}/cache/{ctgov,sec}/`. The cache key is the request parameters plus the page number, not the
opaque page token, so reruns are reproducible offline. Both live sources are rate-limited: CT.gov to 4
requests/s, and EDGAR to at most 10 requests/s with a contact User-Agent from `ONCO_SEC_USER_AGENT`.
Both retry with exponential backoff on 429 and 5xx responses. Live CT.gov queries are restricted to
studies that start inside the link window (`filter.advanced=AREA[StartDate]RANGE[...]`), oldest first.

**Retrieval at corpus scale (`link.retrieval: bulk`, the real-stage default).** The per-family live
queries above are keyed on each family's own time window, so ~390k families would need millions of
requests. The real stage therefore downloads every CT.gov study matching the oncology condition query
(start year 2000 to the as-of year, one year per slice, 1000 per page; ~123k studies in ~130 requests,
~450 MB cached) and lets the blocked engine (1.4) do the matching locally, as on the synthetic data.
EDGAR keeps only the queries that scale with codes and companies rather than families: one per
distinct development code, and one per (target or modality phrase, filer CIK) for assignees whose
alias-table affiliates have CIKs, each over 2001 to as-of in 5-year periods. The live path's per-family
`"<assignee>" "<target>"` fallback is dropped. Trials outside the oncology condition query (for example
a cancer drug run first in a non-oncology indication) are no longer retrieved. On the gold set this
changes end-to-end F1 from 0.842 (live) to 0.831 (bulk; one extra false positive) while retrieval
recall of the positives rises from 0.89 to 0.95 (`reports/real/03_linking_gold_bulk.md`).

Record-side features are extracted with `oncopatent.textmatch`:

- **Targets** come from intervention names and descriptions, titles, keywords and the brief summary.
- **Modality** comes from the lead intervention and titles, then ADC payload names, then WHO INN stems
  (-mab, -vedotin, -leucel, -rasib, ...).
- **Drug codes** come only from intervention names, otherNames, titles and the sponsor's study ID.
  Summaries name comparator drugs, so they are not used.
- **Code keys** drop a trailing salt or form letter, so `DS-8201a`, `DS8201A` and `DS-8201` all become
  `DS8201`.

The live EDGAR full-text search returns metadata only, with no text. The matched query phrase stands
in for the snippet, and features are extracted from that phrase.

**Programs.** Records are grouped into programs by union-find over the *lead* intervention's aliases:
its name, its otherNames, and the code in the sponsor's study ID. Development codes are joined
globally, because a licensee often keeps the licensor's code. Distinctive intervention names (INNs)
are joined only within the same sponsor. Combination partners are never keys. On real CT.gov data,
joining through every intervention chained 1,237 trials into one "program" through shared comparators.
A program's first record date anchors time plausibility, so a Phase 3 trial nine years after priority
still counts as plausible when its program's first Phase 1 trial or 10-K mention came three years
after priority.

### 1.2 Assignee resolution

`normalize_name` builds the comparison key. It:

- converts to upper-case ASCII and removes punctuation;
- joins split letters (`S.A.` becomes `SA`);
- strips legal-form suffixes such as INC, LTD, CO, CORP, AG, GMBH, PLC, SA, KK, NV, BV, LLC and
  KABUSHIKI KAISHA;
- strips ownership tails such as `, a wholly owned subsidiary of …`, `, A Gilead Company` and EDGAR's
  `/WA`;
- expands abbreviations (UNIV becomes UNIVERSITY, CTR becomes CENTER);
- reduces plurals to the singular (PHARMACEUTICALS becomes PHARMACEUTICAL);
- drops leading boilerplate such as `THE TRUSTEES OF` and the words THE and OF, so "UNIV X",
  "University of X" and "The Trustees of the University of X" all match. "X University" stays
  different, because Washington University is not the University of Washington.

`core_name` also removes business descriptors such as PHARMA, PHARMACEUTICAL, THERAPEUTIC, BIO,
BIOLOGIC and ONCOLOGY, the same way for every name. Institutional words (UNIVERSITY, HOSPITAL,
CENTER, ...) are always kept.

A raw name is resolved by trying these steps in order:

| step | rule | score |
|---|---|---|
| 1 | exact alias string, or its normalised key, appears in an alias-table identity row (`self`, `former_name`) | 1.0 |
| 2 | core key matches exactly **one** alias-table entity | 0.97 |
| 3 | rapidfuzz `token_sort_ratio` on core keys reaches `link.fuzzy_threshold` (default 92; keys shorter than 5 characters never fuzzy-match) | ratio / 100 |
| 4 | otherwise, a new entity `E:<core>`; later names with the same core, or a fuzzy match to it, join it | 1.0 |

A normalised or core key that two alias-table entities share (MERCK, for Merck & Co and Merck KGaA)
is treated as ambiguous and is never used to merge.

**Affiliations** come only from alias-table rows with relation `subsidiary`, `acquired` or `licensee`.
A walk of up to two hops gives the affiliated entities for a patent assignee at the record's year:

- **Subsidiary and acquisition** edges are walked in both directions. A parent can run its
  subsidiary's patents, and a subsidiary can run trials under the parent's patents.
- **Licence** edges are walked only from licensor to licensee.
- **Second hop.** The walk may go further up the chain (licensor, then licensee, then the licensee's
  acquirer), or down into a subsidiary. It never goes down into another company the acquirer bought,
  because that company is a sibling, not the developer.
- **Time.** Any edge with `since_year` holds only for records dated in or after that year. An
  acquisition closing during year Y accepts records from year Y, which matches how the synthetic world
  assigns developers. A trial run by the acquirer before the deal gets no affiliation.

Relation weights (`link.relation_weights`) are self 1.0, subsidiary 0.95, acquired 0.95, licensee 0.9,
and a 0.8 discount when the matching party is a collaborator or deal counterparty rather than the
lead sponsor. Curated alias-table edges are near-certain affiliations, and the uncertainty about which
program a patent belongs to is left to target, modality and time. With the first weights (0.85 for
acquired), every perfect "acquired" match sat just below the operating threshold.

`company_entities.parquet` holds one identity row per raw name (`relation` is `self`, or `fuzzy` with
its score) and one row per affiliation edge (`subsidiary`, `acquired` or `licensee`, with
`since_year`). It also has `match_type` and `role` (assignee, sponsor or both).

### 1.3 Licensing and acquisitions (the spec's open question)

**Decision.** Two independent paths handle a patent filed by A and developed by B.

1. **The alias-table path.** A `licensee` row (A licensed to B, `since_year`) or an `acquired` row
   (A acquired by B in year Y) makes B's records count as affiliated with A's patents, through the
   `assignee` component and the time rules above. These rows are hand-maintained and often apply to
   one program only. The real table notes the program, as in UPenn to Novartis (CTL019, 2012). The
   engine applies the edge to all of A's patents, so it never trusts a licence edge alone: a link
   still needs target, modality and time evidence to clear the threshold. Program-scoped edges are
   listed in §4.
2. **The drug-code bridge.** If a normalised development code from a record occurs in a family's text,
   the pair becomes a candidate and scores `drug_code = 1`, whoever the sponsor is. This catches
   licences that are missing from the alias table, as long as the licensee keeps the code.
   A distinctive INN in the family text gives `drug_code = 0.5`. This matters for real follow-on
   patents, which name the INN.

The two paths complement each other. The synthetic world sets the alias table to cover 70% of true
relationships, and in half of the licensee programs the licensee renames the code. Programs that miss
both paths are the residual licensing problem, which shows up in the by-relationship breakdown.

### 1.4 Candidates (blocking, no cross join)

A pair (family, record) is a candidate when the record shares at least one of the following with the
family:

- an affiliated entity (index: entity to families, over each assignee's affiliation closure);
- a development code (index: code to families);
- a distinctive intervention name that occurs in the family text (token index);
- a (target, modality) pair (index: target and modality to families).

The pair must also pass the time gate `0 < record_date − priority_date ≤ link.max_trial_lag_years`
(12). The synthetic run blocks about 0.87M pairs out of the 41M in the full cross product, and about
0.41M survive the gate. Candidate recall is 97% of all true links.

### 1.5 Scoring

Each component score lies in [0, 1], and 0.5 means "unknown", where one side has no extracted value.

| component | definition |
|---|---|
| `assignee` | best path over (family assignee, record party): relation weight × name-match score × collaborator discount |
| `target` | 1 if the family's primary target (title first, never the CD3 effector arm) is among the record's targets; 0.7 for any overlap; 0 for none |
| `modality` | 1 if equal; partial credit for related modalities (ADC~mAb 0.3, bispecific~mAb 0.4, CAR-T~cell therapy 0.6, ...); 0 otherwise |
| `drug_code` | 1 for a shared code; 0.5 for an INN found in the family text; 0 otherwise |
| `time` | prior on the program lag (program's first record − priority): a log-normal kernel (median 2.5 y, σ 0.7, equal to 1 at the median) plus a follow-on component `0.6·exp(−|lag|/3)` for patents filed while the program already runs |

`confidence = sigmoid(bias + Σ w_i · s_i)`. The hand-set weights are in `link.weights`. Every scored
pair goes to `link_candidates.parquet` (the audit trail; it also carries `relation`, `via`,
`program_key`, `program_lag_years` and the two entity IDs). Pairs with `confidence ≥ link.min_confidence`
go to `links.parquet`. `link.max_families_per_program` can also keep only the top-k families per
record. Code matches are always kept. It is off by default (see §3.1).

### 1.5b Evidence gates at corpus scale (real data)

The gold set scores pairs, so it never saw how many links one patent gets across the whole corpus.
The first full real run (387k families, 126k CT.gov studies, 65k filings) linked **284k families
(73%)** through 15.1M links. The median family had 6 links, and the 99th percentile had 717.
Three mechanisms caused this, and each now has a config switch:

| problem | fix | effect (real) |
|---|---|---|
| target + modality + timing alone clear the 0.5 threshold (sigmoid(2 + 1.2 + 1 − 4) = 0.55), so a PD-1 antibody patent linked to every PD-1 trial in the world (4.8M links with relation `none`) | `link.require_party_match`: an affiliated sponsor or collaborator, or an exact development-code match (licensing deals missing from the alias table) | gold F1 0.831 → 0.842 (bulk), 0.842 → 0.853 (live); `none` links 4.8M → 25k |
| the intervention-name bridge matched comparators, standard of care, procedures and generic words that CT.gov uses as intervention names ("application" occurs in 105k family texts, "imatinib" and "cytarabine" in thousands) | `link.name_bridge_max_families: 50`: drop names found in more than 50 family texts; 1,809 of 5,685 matching names dropped | synthetic unchanged (no name above 50) |
| same sponsor with an **unknown** target (0.5) still scores ≥ 0.65, and only **18%** of CT.gov trials have a text-matched target. A sponsor that runs hundreds of trials (Roche, Novartis, Zhejiang University, Dana-Farber) linked every one of its patents to every one of its trials: 29% of families positive, mostly "the assignee runs trials" | `link.require_program_evidence`: a party match plus a target overlap (≥ 0.7) or a code/name match, or an exact code match on its own; trial-side targets come from the LLM (`extract_trials`, below) | 29% → 2.3% positive before LLM trial targets |

The gates live in `engine.link_mask`, which the link stage, the synthetic finish and the gold
evaluation all call, so the reported gold metrics always use the same rule as the pipeline.

**Trial-side LLM extraction (`python -m oncopatent run extract_trials`).** The stage runs on demand
after `link`, because it needs the CT.gov download. Prompt `trial-v1` reads the title, interventions
(type, other names, description), arms, conditions and brief summary, and returns the investigational
agent's `targets`, `modality` (plus `none` for non-drug studies) and `drug_codes`. Named drugs resolve
to their targets (pembrolizumab → PDCD1). Comparators, background therapy and supportive care are
excluded.

- **Scope:** 71k interventional studies with a drug, biological, genetic or combination-product
  intervention. The 49k with a party-matched candidate go first.
- **Runs:** chunked on the homelab like the patent pass (`ONCO_STAGE=extract_trials`).
- **Use:** the next `link` run replaces the text-matched trial targets and modality with the LLM
  answers and adds the LLM codes (`extract.trials.apply_trial_extractions`).
- **Pilot:** 40 trials, of which text matching found a target for 2 and the LLM for 34.

### 1.5c Ownership changes at corpus scale (stage `ownership`)

The strict rule needs a party match, so a patent whose asset was sold or licensed can only link
through the alias table or a shared development code. The hand table was built for the gold set
(30 companies), and early patents rarely name a code, so at corpus scale most sold assets would be
missed. That bias falls on small biotechs and universities, the out-licensing case the project is
about. `python -m oncopatent run ownership --set project.dataset=real` adds two public sources:

| source | what it adds | real run (2026-11-16) |
|---|---|---|
| **USPTO patent assignments** (OCE Patent Assignment Dataset). Read from the release CSVs when present (`ownership.uspto.csv_dir`; the 2023 release covers 1970–2023, but data.uspto.gov needs a free ODP API key), else from the BigQuery copy `patents-public-data.uspto_oce_assignment` (2016 release) | recorded transfers of our US publications: company assignments, mergers, name changes (employer assignments, security interests and releases dropped). The new owner becomes a **later owner** of the family, a party from the transfer year on (relation `assigned`, weight `relation_weights.assigned` 0.95; earlier records get no affiliation) | 312k US publications looked up (1.7 GB of the BigQuery free tier); 40,443 transfers on 19,573 families, 7.7k of them to an owner that is not on the front page |
| **Wikidata** company ownership (parent organisation P749, has subsidiary P355, owned by P127 inside the pharma/biotech universe), with start/end dates | generated alias rows in `data/aliases/wikidata_affiliations.csv`, loaded after the hand table (`paths.aliases_extra`); end dates become `until_year` (divestitures) | 1,791 pharma/biotech organisations → 1,213 rows, 651 entities; 113 dated acquisitions, 139 same-name subsidiaries |

Rules that keep Wikidata from hurting resolution:

- **The hand table wins.** A Wikidata company whose name matches a hand-table name becomes that
  entity, unless another, unconnected Wikidata company uses the same name ("Merck" is both Merck & Co.
  and Merck KGaA). A subsidiary whose normalised or core name equals its parent's (Novartis Pharma AG)
  is merged into the parent. Names that two entities would share are dropped, and so is any Wikidata
  name whose core key belongs to a different hand entity: "Novartis Pharma GmbH" must keep resolving
  to Novartis through its core key NOVARTIS. A check over all 407k distinct assignee and sponsor
  names found this case (Bayer, Novartis and Takeda names had moved to new entities) before the fix.
  The same check found Wikidata alternative names with a generic core ("California Life Company" for
  Calico, "INC Research" for Syneos) claiming thousands of unrelated names, so an alternative or
  official name is kept only when it shares a word with the company's label, and core keys shorter
  than 4 characters are dropped.
- **No undated acquisitions.** Wikidata rarely dates an acquisition (94 of 933 pharma ownership
  statements; Seagen, Array and Loxo have none). An undated edge is kept as an always-valid
  `subsidiary` only when child and parent share a name token (Pfizer Ireland, MSD Finland). An
  independently named child (Medivation, Spark, Kite) is an acquisition of unknown date. It is dated
  by the child's dissolution year when Wikidata has one, and otherwise left out and listed in
  `data/aliases/wikidata_undated_review.csv`. An always-valid edge would link the acquirer's pre-deal
  trials to the target's patents.
- **Hand-dated deals.** The hand table gained 54 well-known oncology acquisitions with their closing
  year (Medivation → Pfizer 2016, Pharmacyclics → AbbVie 2015, Tesaro → GSK 2019, Micromet → Amgen
  2012, ...) and identity rows for eight acquirers. These rows note that the year comes from public
  announcements and needs a source check.

**Effect on the gold set: none so far.** The gold companies were already in the hand table, and no
gold prediction changes (bulk F1 0.678, live 0.643, both from the strict rule while trial targets are
pending). The effect shows only at corpus scale. Licences remain the gap: neither source records them
(USPTO licence recordings are rare). SEC exhibits with licence agreements are the next source, and
Exhibit 21 subsidiary lists would date acquisitions by first appearance.

### 1.6 Learned weights

`evaluate.py` fits a logistic regression of the truth label on the five component scores. It also
fits an empirical lag prior: P(true | program-lag bin), smoothed and scaled to a maximum of 1. Both
are fitted on **train companies only** and compared with the hand-set weights on **held-out
companies**. Families are split by the core name of their primary assignee, so a company never
appears on both sides. A temporal split (priority year ≥ 2013 held out) is a robustness check.
Random pair splits would leak, because sibling patents of one company share sponsors and records.

## 2. Evaluation design

**Synthetic, against `truth_links`.** Only `evaluate.py` reads the truth tables.

- **Pair level:** precision, recall and F1 of (family, source, record). Recall counts *all* true
  links, so a link that was never retrieved is a miss.
- **Family level:** does the family get at least one correct trial link? Precision is over families
  with at least one predicted CT.gov link; recall is over families with at least one true CT.gov link.
  This is what the tier-2 label consumes.
- **PR curve** over thresholds 0.05–0.95, plus average precision (AP scaled by candidate recall, i.e.
  measured against all true links).
- **Breakdowns:** true relationship (self, subsidiary, acquired, licensee), source, the family's true
  modality, the predicted relation path, and the blocking route.
- **Error analysis:**
  - false positives are categorised by the truth tables as a sibling patent of a real program, a
    decoy in-licensed program of an in-set company, or an external decoy;
  - false negatives are split into "not retrieved" and "retrieved but below threshold", by relationship.
- **Ablation:** drop each component in turn. The logistic regression is refitted without it, and the
  hand-set weights are rerun with that weight set to 0.

**Real gold set** (`data/gold/`, 77 pairs, 38 positive, 16 patents, built by the gold agent).

- **Family records.** For each patent, a family-like record is built from `gold_patents.jsonl` and
  its features are extracted with textmatch from the title, abstract and claims.
- **Retrieval.** Candidates come live from CT.gov and EDGAR exactly as the real stage retrieves them
  (`live.py`):
  - sponsor names from the alias table (own and affiliated entities) × target term;
  - development codes;
  - target AND modality terms;
  - EDGAR phrases.
- **Three measures:**
  - **end-to-end:** the record was retrieved, blocked, passed the gate and scored at or above the
    threshold;
  - **scorer-only:** every gold record is also fetched directly (by NCT ID; SEC filings through
    full-text search on the program's codes) and scored without retrieval;
  - **retrieval recall:** whether the gold record was retrieved at all.
- **Breakdowns:** by rationale tag (`[pos:licensee]`, `[neg:before_priority]`, ...), by source, and
  for positives inside vs. beyond the 5-year label window.
- **Sponsor-drift variant.** CT.gov shows the *current* sponsor (Gilead on Immunomedics trials, BMS on
  the 2006 Medarex trial). So every variant is also run with acquisition dates evaluated at the as-of
  year for CT.gov sponsors.

All raw responses are cached under `data/real/cache/`, and `--offline` replays them.

## 3. Results

### 3.1 Synthetic world (5,845 families, 2,643 trials, 4,412 filings, 3,948 true links)

Candidate recall is 96.9%. All numbers below are on **held-out companies** (company split), except
the last block. Threshold 0.5. AP is measured against all true links.

| model | AP | pair P | pair R | pair F1 | best F1 (thr) | family P | family R | family F1 |
|---|---|---|---|---|---|---|---|---|
| hand-set config weights | 0.483 | 0.027 | 0.951 | 0.052 | 0.451 (0.90) | 0.115 | 0.959 | 0.205 |
| learned weights, hand lag prior | 0.480 | 1.000 | 0.164 | 0.281 | 0.462 (0.25) | 1.000 | 0.193 | 0.324 |
| **learned weights + learned lag prior** | **0.567** | 0.697 | 0.380 | **0.492** | 0.572 (0.20) | 0.731 | 0.476 | **0.577** |

The temporal split (priority ≥ 2013 held out) gives the same ordering: pair F1 0.050, then 0.391, then
0.517, and family F1 0.208, then 0.447, then 0.591.

**Learned vs hand-set weights.**

- **Ranking is about the same.** The hand-set and learned weights rank pairs equally well (AP 0.483
  vs 0.480).
- **The hand-set bias is the problem.** The hand-set bias (−4) is too permissive for a logistic sum of
  five components where "unknown" scores 0.5. Target, modality and time alone give
  σ(−4+2+1.2+1) = 0.55, so every same-target, same-modality record crosses 0.5 (P = 0.03).
- **The learned model is calibrated.** Its weights are assignee 5.3, target 5.4, modality 2.8,
  drug_code 7.4, time 3.3, bias −16.0. A link now needs sponsor, target and timing together.
- **The real gain is the learned lag prior** (AP 0.48 to 0.57). True programs surface 0.5–2.5 years
  after priority: first 10-K mention, then Phase 1. A company's other same-target patents are spread
  over decades.

The stage adopts learned weights only if they beat hand-set by at least 0.05 pair F1 on held-out
companies without losing AP or family F1 (`link.weights_source: auto`). They do on synthetic data, so
the synthetic `links.parquet` uses the model refitted on all synthetic families
(`artifacts/synthetic/link/learned_model.json`). **Real runs keep the hand-set weights**: on the real
gold set the synthetic-learned models collapse (scorer-only recall 0.08 or 0.00, §3.2), because they
encode the synthetic world's calibration and lag distribution.

**Chosen model, all synthetic families** (in-sample for the learned model):

| level | P | R | F1 |
|---|---|---|---|
| pair | 0.637 | 0.453 | 0.530 |
| family, at least 1 correct trial link | 0.658 | 0.572 | 0.612 |

**By true relationship (the licensing problem).** Recall is the share of true links predicted, and
candidate recall the share retrieved at all:

| relationship | true links | candidate recall | recall | family trial recall |
|---|---|---|---|---|
| self | 3,154 | 0.998 | 0.495 | 0.617 |
| subsidiary | 380 | 0.818 | 0.324 | 0.403 |
| licensee | 328 | 0.872 | 0.287 | 0.370 |
| acquired | 86 | 0.919 | 0.128 | 0.214 |

Links that run through a non-self relation are fewer and less precise. By predicted relation path,
precision is 0.64 for self, 0.65 for licensee, 0.50 for subsidiary and 0.16 for acquired. Acquirers
run their own same-target programs, so an acquisition edge invites false positives. The 30% of
relationships missing from the seed alias table is what leaves 13–18% of subsidiary and licensee
links unretrieved.

**By source:** CT.gov P 0.645, R 0.516; SEC P 0.633, R 0.429. The SEC snippets often say
"product candidate" or "our lead candidate", with no modality or code.

**Ablation** (held-out companies, logistic regression refitted without the component):

| dropped | AP | pair F1 | family F1 |
|---|---|---|---|
| (none) | 0.567 | 0.492 | 0.577 |
| assignee | 0.234 | 0.291 | 0.334 |
| target | 0.289 | 0.290 | 0.334 |
| time | 0.375 | 0.285 | 0.329 |
| drug_code | 0.396 | 0.321 | 0.396 |
| modality | 0.506 | 0.416 | 0.465 |

Every component helps. Assignee, target and time carry the most.

**Errors.**

- **False positives:**
  - 86% are a real program's record linked to a sibling patent of the same company with the same
    target and modality;
  - 13% are decoy in-licensed programs of in-set companies (same sponsor, target and modality, but no
    patent in the set).
- **False negatives:** 94% are retrieved but scored below threshold (unknown target or modality, or
  an implausible lag). 6% are never retrieved (affiliation missing from the alias table, and the
  licensee renamed the code).
- **Top-3 families per record (`cap3`)** does not improve F1 at the operating threshold with the
  learned model (0.492 vs 0.492), so it stays off.

### 3.2 Real gold set (77 pairs, 38 positive, 16 patents, 17 programs)

Hand-set weights, threshold 0.5. Retrieval covered 142 CT.gov queries (6,951 trials) and 42 EDGAR
queries (997 filings).

| variant | end-to-end P | end-to-end R | end-to-end F1 | scorer-only P | scorer-only R | scorer-only F1 | retrieval recall |
|---|---|---|---|---|---|---|---|
| hand-set (spec rule: acquisition counts from since_year) | 0.806 | 0.658 | 0.725 | 0.795 | 0.816 | 0.805 | 0.789 |
| hand-set, CT.gov sponsor = current owner | **0.818** | **0.711** | **0.761** | 0.805 | 0.868 | 0.835 | 0.789 |
| learned weights + lag prior (synthetic) | 1.000 | 0.053 | 0.100 | 1.000 | 0.079 | 0.146 | 0.789 |
| learned weights (synthetic), hand prior | 0 | 0 | 0 | 0 | 0 | 0 | 0.789 |

By gold case (hand-set, CT.gov sponsor = current owner):

- **Positives:**
  - self: 16/20 end-to-end, 20/20 scorer-only;
  - subsidiary: 5/6 and 6/6;
  - acquired: 2/4 and 2/4;
  - licensee: 4/8 and 5/8.
- **Negatives:**
  - before_priority: 0/4 predicted, as the time gate requires;
  - competitor_mention: 0/4;
  - same_target_diff_sponsor: 1/17;
  - same_target_diff_modality: 0/4 end-to-end, 1/4 scorer-only;
  - **same_sponsor_diff_program: 5/10 predicted.** The patent-side target is unknown (textmatch finds
    nothing in the patent) or wrong, so "same sponsor, plausible time" is enough to clear 0.5.

By source: CT.gov end-to-end P 0.77, R 0.74; SEC P 1.00, R 0.64.

**Window.** Scorer-only recall is 0.91 for positives within 5 years of priority and 0.67 beyond.
Beyond-window pairs are G007, G008 and G009 (the 2002 Immunomedics platform patent, 8–11 years),
G022, G024 and G029. None is excluded by `max_trial_lag_years = 12`. G007 and G009 miss because the
platform patent's extracted target and modality are wrong (it names many antibodies; "bispecific").

**Time-rule case.** NCT01029366 (UPenn's CART-19 pilot of the very CAR claimed in US8911993B2)
started before the priority date. The time gate correctly never links it, though it is the right
program. "Program identity" recall would count it.

**Remaining licensing misses.**

- **G019 (Loxo 2017 filing for the Array RET patent).** Array licensed to Loxo, and Loxo was acquired
  by Lilly only in 2019. The alias table models this licence as Array to Lilly (2013), so 2017 Loxo
  records have no affiliation.
- **G036, G037, G038 (PSMA-617).** The licence went DKFZ/Heidelberg to ABX to Endocyte (2017), and
  Endocyte was acquired by Novartis in 2018. The table carries DKFZ to Novartis (2017), so Endocyte's
  2017–18 records do not connect.
- **G037 (TheraP).** It is sponsored by ANZUP with Endocyte only as a collaborator.

These are alias-table modelling gaps, not engine failures. A licensor-to-original-licensee row (for
example DKFZ to Endocyte 2017) would close them.

## 4. Limitations

- **Sibling patents are the dominant error.** A company's same-target, same-modality patents are
  indistinguishable without a drug code, apart from timing. Most synthetic false positives are a real
  program's trial linked to the wrong patent of the right company. Real portfolios behave the same
  way, and on real data many of these "errors" are arguably true links: several patents protect one
  program.
- **Patent-side extraction limits the real results.** The shared vocabulary has no RET, EPAS1, ENPP3,
  FLT3 or AXL. Platform patents (the DXd linker patent, the Immunomedics CL2A patent) list many
  antibodies. The Padcev patent names Nectin-4 by its internal ID. LLM extractions
  (`extractions.parquet`, used automatically when present) should help.
- **Licence edges are per company, not per program.** A program-specific licence (UPenn to Novartis,
  CTL019) affiliates all of the licensor's patents with the licensee from `since_year` on. Target,
  modality and time have to reject the rest.
- **Sponsor drift on CT.gov** breaks the "acquisition only counts after since_year" rule for trials
  that began before the deal. This is reported as a separate variant rather than silently relaxed.
  `link.ctgov_sponsor_is_current: true` evaluates CT.gov sponsors' affiliations at the as-of year for
  real runs. On the gold set that adds 2 true positives (end-to-end F1 0.725 to 0.761). The default
  stays `false`, the spec rule.
- **EDGAR full-text search** returns no text. The SEC features are only the query phrase, and the
  index starts in 2001.
- **Synthetic-learned weights don't transfer.** They encode the synthetic world's calibration and its
  lag distribution, so real runs default to the hand-set weights (`link.weights_source: auto`).
