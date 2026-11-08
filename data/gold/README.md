# Real-data gold set: patent → drug-program links

This is the hand-curated evaluation set for the linking engine (spec §4.3). It is used to report
linking precision and recall on real public data. Each row pairs a real oncology patent with a real
ClinicalTrials.gov trial or SEC filing. Rows are labelled **1** (the record is a development signal of
the program the patent protects) or **0** (it looks plausible but is not).

| file | content |
|---|---|
| `gold_links.csv` | 77 labelled patent ↔ record pairs (38 positive, 39 negative) |
| `gold_patents.jsonl` | 16 patent records parsed from Google Patents HTML (title, abstract, full claims, assignees, inventors, dates, CPC, family ID, PTE events) |
| `../aliases/company_aliases.csv` | alias and affiliation table (130 rows, 28 entities) covering every assignee and sponsor in the set |
| `scripts/` | the fetch, parse and build scripts that produced the files above |
| `raw/` | cached primary records (gzip; about 9 MB; gitignored by `data/*/raw/`) |

Snapshot date: **2026-11-08** (`retrieved` field; CT.gov and EDGAR were queried the same day).

## How it was built (nothing long is hand-typed)

1. **Pick the patent for each program**, preferring the composition-of-matter patent. A patent is
   accepted only when a primary source ties it to the marketed drug. `build_links.py` re-checks the
   evidence automatically, and the evidence is quoted in each positive's `rationale`:
   - **USPTO patent-term extension.** The legal-events section of the Google Patents page carries a
     PTE application whose *PRODUCT NAME* is the drug: Enhertu (US9808537B2), Padcev (US8637642B2),
     Trodelvy (US7999083B2), Keytruda (US8354509B2) and Opdivo (US8008449B2).
   - **FDA Orange Book.** `patent.txt` lists the patent, usually flagged as a drug-substance patent,
     for the NDA: Lumakras 214665 (US10519146B2), Krazati 216340 (US10689377B2), Tagrisso 208065
     (US8946235B2), Retevmo 213246 (US10112942B2), Welireg 215383 (US9908845B2) and
     Pluvicto 215833 (US10398791B2).
   - **Patent text and claims**, used for biologics with neither of the above:
     - the anti-TROP2 + DXd claims and the TINA1 antibody (Dato-DXd);
     - huMov19 and the FOLR1 CDR claims (mirvetuximab);
     - EM1-mAb and the EGFR/c-Met bispecific sequence claims (amivantamab; DrugPatentWatch also lists
       this patent under Rybrevant, as secondary corroboration);
     - the CD19-scFv / CD8α / 4-1BB / CD3ζ CAR claims (CTL019);
     - the two-VHH BCMA CAR claims (cilta-cel).
   - **SEC statements** backing the two cell therapies:
     - Novartis 20-F filed January 2013: "CTL019 … Compound licensed from University of Pennsylvania".
     - Legend 20-F for FY2022: it owns the "PCT application filed in August 2016 … relating to the
       cilta-cel" product. US10934363B2 was filed 2016-08-10.
2. **Fetch and parse the patent.** `gp_fetch.py` downloads `https://patents.google.com/patent/<NUM>/en`
   and parses it with BeautifulSoup, reading the `itemprop` fields. Assignees are the
   `assigneeOriginal` values as printed; current assignees are kept separately in
   `assignees_current`.
3. **Pick the records.**
   - `ctgov.py` queries the CT.gov API v2 by intervention code, sorted by start date, and the earliest
     interventional trials whose start date falls after the priority date are chosen. Where possible
     these are within about 5 years of priority.
   - `sec.py` uses EDGAR full-text search. The earliest 10-K, S-1, F-1 or 20-F from the assignee or its
     licensee/acquirer that names the code is chosen, and the document is downloaded to confirm the
     mention.
4. **Build and verify.** `pairs_spec.py` holds only choices: which patent, which record, the label,
   the relation type and a short note. `build_links.py` fills in everything factual from the cached
   records: assignee, priority date, sponsor, start or filing date, and accession number. It then runs
   these checks:
   - the record contains the program's drug-code regex (in interventions, other names or titles, or
     in the SEC text);
   - for positives, the patent-to-program evidence is present and `record_date > priority_date`;
   - for `before_priority` negatives, `record_date < priority_date`;
   - for CT.gov records, the study is interventional.

   `verified = y` only when every check passes and both the patent page and the record were fetched.
   All 77 rows are currently `y`.

Rebuild: `python data/gold/scripts/build_links.py`, then `python data/gold/scripts/gp_fetch.py build`.
Tests: `.venv/Scripts/python.exe -m pytest tests/test_gold_files.py`.

## Columns and conventions

- `program_name`, `drug_codes`, `modality` and `targets` describe **the program in the record**. For
  positives that is the patent's program. For negatives it is the decoy program, for example T-DM1 in
  a KATHERINE row paired with the Enhertu patent. Targets are HGNC symbols (HIF-2α = `EPAS1`).
- `record_date` is the trial start date from CT.gov, or the SEC filing date. CT.gov month-only dates
  (`YYYY-MM`) are normalised to day 01.
- `record_sponsor` is the CT.gov lead sponsor **as it appears today**, or the EDGAR filer name.
- `rationale` starts with a machine-readable tag:
  - positives `[pos:<relation>]`, where relation describes the sponsor/filer vs the assignee:
    `self`, `subsidiary`, `acquired` or `licensee`;
  - negatives `[neg:<type>]`, where type is one of:
    - `same_target_diff_sponsor`
    - `same_sponsor_diff_program`
    - `same_target_diff_modality`
    - `before_priority`
    - `competitor_mention`

## Counts

| | positives | negatives |
|---|---|---|
| total pairs | 38 | 39 |
| ClinicalTrials.gov | 27 | 35 |
| SEC filings | 11 | 4 |

The modality counts below are for the program described in the row. For negatives that is the decoy
program.

| modality | positives | negatives |
|---|---|---|
| adc | 11 | 9 |
| small_molecule | 11 | 15 |
| car_t | 6 | 6 |
| mab | 5 | 4 |
| radioligand | 3 | 2 |
| bispecific | 2 | 2 |
| other | 0 | 1 |

**Positive relations:** self 20, licensee 8, subsidiary 6, acquired 4.

**Negative types:** same_target_diff_sponsor 17, same_sponsor_diff_program 10,
same_target_diff_modality 4, before_priority 4, competitor_mention 4.

**17 programs on 16 patents:**

| modality | programs |
|---|---|
| ADC | trastuzumab deruxtecan, datopotamab deruxtecan, enfortumab vedotin, sacituzumab govitecan, labetuzumab govitecan, mirvetuximab soravtansine |
| small molecule | sotorasib, adagrasib, osimertinib, selpercatinib, belzutifan |
| PD-1 mAb | pembrolizumab, nivolumab |
| bispecific | amivantamab |
| CAR-T | tisagenlecleucel, ciltacabtagene autoleucel |
| radioligand | 177Lu-PSMA-617 |

## Caveats an evaluator must know

- **Licensing: sponsor ≠ assignee.** A matcher that uses only the assignee name will miss these:
  - CTL019 is assigned to UPenn and run by Novartis.
  - PSMA-617 is assigned to DKFZ and Heidelberg University, went to ABX, then Endocyte, then Novartis.
  - Selpercatinib is assigned to Array but was developed by Loxo, which Lilly acquired.
  - Cilta-cel is assigned to Legend Biotech USA, and CARTITUDE-1 is sponsored by Janssen.
  - TheraP (NCT03392428) has an academic sponsor (ANZUP) with Endocyte only as a collaborator.

  `company_aliases.csv` carries **program-specific licensee rows**, such as
  `University of Pennsylvania → novartis (licensee, 2012)`. The `note` names the program. A linker
  should still require a target or drug-code match before trusting a licensee edge.
- **Sponsor names drift on CT.gov.** Records show the current owner, not the sponsor at trial start:
  - Immunomedics trials now show Gilead;
  - Medarex's 2006 MDX-1106 trial shows Bristol-Myers Squibb;
  - LIBRETTO-001 shows Eli Lilly;
  - ARROW (pralsetinib) shows Hoffmann-La Roche.

  The alias table maps both names.
- **One patent can cover several programs.** US7999083B2 claims MAb-CL2A-SN-38 conjugates with a
  list of antibodies, including hRS7 (sacituzumab, IMMU-132) and hMN-14 (labetuzumab, IMMU-130). Both
  are labelled positive. In the same way, US9808537B2 (the DXd linker-payload) claims a generic
  "antibody". Patritumab deruxtecan and Dato-DXd trials are therefore **not** used as negatives for
  it. Dato-DXd's own patent (US10227417B2, anti-TROP2 only) is used instead, with a DS-8201 trial as
  a same-sponsor negative.
- **Trials before priority.** NCT01029366 is UPenn's CART-19 pilot of the very CAR claimed in
  US8911993B2. It started 2010-03-17, before the 2010-12-09 priority date. It is labelled 0 because
  the §4.3 rule requires start > priority, but it is the *right program*. Report it separately if you
  want "program identity" recall rather than "rule-consistent link" recall. The other
  `before_priority` negatives are different programs from an affiliated sponsor.
- **Window.** The sacituzumab/labetuzumab platform patent has a 2002 priority date, and its trials
  started 2011–2012. That is outside a 5-year label window but inside `link.max_trial_lag_years`
  (12). Three other positives fall more than 5 years after priority:
  - G022, the Peloton S-1 for belzutifan, at 5.6 years;
  - G024, KEYNOTE-002, at 5.4 years;
  - G029, CHRYSALIS-2, at 6.8 years.

  Each of those programs also has an earlier pair inside the window.
- **Competitor mentions.** Four SEC negatives are filings by *unaffiliated* companies that name the
  drug code: Synta (IMMU-132), Endocyte (IMGN853), Revolution Medicines (AMG 510) and Turning Point
  (LOXO-292). They test the assignee component. Under a looser "any public mention" definition of
  tier 1 they could be argued either way, so you can drop the `competitor_mention` rows if your label
  definition differs.
- **Current-assignee surprises on Google Patents.**
  - The PSMA-617 CoM patent's current assignees are shown as *Novartis AG* and *Molecular Insight
    Pharmaceuticals*. Molecular Insight is a Progenics (now Lantheus) subsidiary; Progenics' FY2018
    10-K describes a lawsuit disputing ownership of PSMA-617 composition-of-matter filings. The
    Progenics 10-K was deliberately **not** used as a pair.
  - The nivolumab patent's current assignee is *E.R. Squibb & Sons*.
  - The pembrolizumab patent is assigned to *MSD Oss B.V.*, ex-Organon.
- **Combination trials.** Some positive trials combine the drug with others, for example CHRYSALIS-2
  (lazertinib ± amivantamab). Negatives were chosen so that the decoy trial does **not** contain the
  patent's drug. For example, the vibostolimab trial was rejected for pembrolizumab because it has a
  pembrolizumab arm.
- **Not included (could not verify).**
  - **Teclistamab.** US10072088B2 (Janssen anti-BCMA) names the BCMA×CD3 molecule *BCMB72*, but no
    primary source tying BCMB72 to teclistamab or JNJ-64007957 was found. Teclistamab appears only on
    the record side, in a negative.
  - **Tarlatamab.** The candidate US10851170B2 turned out to claim **CD70**×CD3, not DLL3. The
    correct granted DLL3 patent could not be identified.
  - **Tucatinib.** US8648087B2 is in the Orange Book for NDA 213411, but its Google Patents page
    could not be fetched because of HTTP 503 rate limiting. Four prepared pairs sit in
    `pairs_spec.PENDING_PAIRS`.
- Only US publications are used, one representative per family (`family_id` is the DOCDB family on
  the Google Patents page). Join to the BigQuery families table by `family_id`.
