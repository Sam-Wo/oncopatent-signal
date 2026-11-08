# Leakage audit: development-likelihood model

**Prediction time.** Each family is scored as of its own
`t* = priority_date + devmodel.feature_horizon_months` (default 36 months). A feature is admissible
only if its value could have been computed from the public record on `t*`. The outcome (label) is
whether a linked trial/SEC signal appears in `[priority, priority + N years]`. The label window overlaps
the feature horizon, so the family's **own** links are excluded from every feature, at any date.

Implementation: `src/oncopatent/devmodel/features.py`. Tests: `tests/test_devmodel.py`.

## Two visibility rules used throughout

1. **Own publications.** Only publications with `publication_date <= t*` count, never the "as of
   today" aggregates in `families.parquet` (`n_jurisdictions`, `n_publications`, `countries`,
   `n_backward_citations`, union `assignees`).
2. **Visible prior families.** Another family *j* counts for family *i* only if
   `priority_j < priority_i` **and** *j*'s first publication is `<= t*_i`. An earlier priority date
   alone is not enough: an application that is still unpublished on `t*_i` was secret at the time.

## Feature table

| feature(s) | source | as-of rule | why it is safe |
|---|---|---|---|
| `family_size_t`, `n_jurisdictions_t`, `has_ep_t`, `has_wo_t` | `publications` | publications with `publication_date <= t*` | Later national-phase entries, validations and grants are dropped. This is the fix for the `families.n_jurisdictions` trap. |
| `n_backward_citations_t` | `publications.cited_publications` | union over publications dated `<= t*` | Citations added at grant (examiner citations years later) are excluded. |
| `backward_inset_citations_t` | `family_citations` (citing = family) | `citation_date <= t*` | `citation_date` is the publication date of the citing publication. |
| `fwd_citations_t` | `family_citations` (cited = family) | `citation_date <= t*` | Only citations published by t*. The all-time count is the leaky version (see demo). |
| `n_claims`, `n_independent_claims`, `first_indep_claim_words`, `shortest_indep_claim_words` | `publications.claims` | earliest publication with English claims and `publication_date <= t*` | Avoids claims amended at grant. `families.claims` comes from the representative publication, which may be later. |
| `n_assignees_t`, `has_co_assignee`, `is_academic` | `publications.assignees` | publications dated `<= t*` | Later reassignments (e.g. to an acquirer) are invisible. |
| `modality_*`, `claim_type_*`, `n_targets` | `extractions` | static: describes the invention as filed | **Residual risk:** the extractor reads the representative publication's abstract + independent claims, and that publication can postdate t*. Measured share of representative publications after t*: 0.0% on synthetic data (`metrics.json: rep_publication_after_tstar_share`). Re-check on real data, where a US B grant can be the representative. |
| `target_prior_families`, `target_prior_families_3y`, `target_years_since_first`, `target_modality_prior_families` | `extractions` + `families.priority_date` + first publication date | visible prior families only (rule 2) | Counts families that existed **and were public** by t*. |
| `assignee_prior_families`, `assignee_prior_families_3y`, `assignee_prior_families_log` (size) | first assignee on the earliest publication dated `<= t*`, name-normalised | visible prior families of the same normalised assignee | No entity resolution, because acquisitions happen at dated points and the current alias table would leak post-t* corporate structure. |
| `assignee_prior_trial_families`, `assignee_prior_signal_families`, `assignee_trial_rate` (track record) | `links` of **other** families | prior visible families of the same assignee whose linked interventional trial (resp. any signal) is dated `<= t*` | Trials or filings after t* do not count, and the family's own links never count. **Caveat:** the *link* itself is inferred today. The record and its date were public at t*, but the linker's confidence uses today's knowledge (e.g. alias tables). |
| `emb_max_sim_prior`, `emb_mean_sim_prior`, `emb_top10_sim_prior` | embeddings (`cfg.paths.embedding_vectors(tag)`) | cosine similarity to visible prior families only | Only earlier, published families enter the comparison. See the embedding row below for the choice of encoder. |
| **embedding encoder choice** | `artifacts/{ds}/embeddings/{tag}` | `finetuned_pre{Y}` with `Y <= devmodel.test_from_year`, else `base`. **Never the plain `finetuned` tag.** | The plain `finetuned` encoder was trained contrastively on *all* citation pairs, including citations made after t*. Similarity in that space partly encodes "will be cited by / will cite", i.e. future information, even though the cosine is only taken against earlier families. `base` (zero-shot) carries no citation signal. `finetuned_pre{Y}` only saw citations dated before 1 Jan Y, so for test families (priority >= test_from_year >= Y) it carries none of their future. Training rows before Y still get a mildly leaky signal, which can only hurt test performance and never inflates it. The rolling-origin evaluation drops embedding features for origins earlier than Y. Selection: `features.choose_embedding_tag`; test: `test_embedding_tag_never_plain_finetuned`. |
| `priority_year` | `families` | n/a | Written to the feature file for splitting only; **not** a model feature (trees cannot extrapolate time). |

**Excluded on purpose:** the family's own trials/filings at any date (they are the label),
`families.n_jurisdictions` / `n_publications` / `n_backward_citations` / `countries` (as of today),
all-time forward citations, `company_entities` relations (time-dependent corporate structure),
and anything from the synthetic `truth_*` tables (evaluation only).

## Split-level leakage

- **Strict temporal split.** Train on priority year < `test_from_year`, test on later labelled years.
  Validation for early stopping and tuning is the last `val_years` of train. There are no random splits.
- **Label availability (embargo).** Training labels for priority years just before `test_from_year`
  close after the first test family's t*. That is fine for a backtest, but a model deployed on that day
  could not have used them. The report includes an *embargo* row that trains only on years
  `< test_from_year − ceil(N − horizon)`, which is the deployment-realistic variant.
- **Recent families** (window not elapsed) are scored (`split = unlabeled`) but never trained on.

## Automated tests (`tests/test_devmodel.py`)

| test | what would fail it |
|---|---|
| `test_features_ignore_everything_after_cutoff` | The world is perturbed after a cutoff C: later publications are deleted and fake ones injected in new countries with different claims, assignees and citations; later citations are deleted and random ones injected; later links are deleted and a trial is added for every family; `families.n_jurisdictions` is scrambled; embeddings of families unpublished by C are replaced. Every family with t* <= C must keep identical features. |
| `test_removing_later_families_changes_nothing_earlier` | Deleting all families with priority > C changes features of families with t* <= C. |
| `test_publication_before_tstar_is_seen_and_after_is_not` | Sanity check that the features react to a publication one day *before* t* and ignore one a day *after*. |
| `test_prior_counts_match_bruteforce` | A brute-force oracle for target/assignee prior counts under visibility rule 2. The toy world contains earlier-but-unpublished families. |
| `test_track_record_counts_only_pre_tstar_trials` | Moving a prior family's trial from before to after t* changes the track record by exactly 1. |
| `test_own_links_never_used` | Adding a link to the family itself changes any of its features. |
| `test_no_today_columns_in_features` | A `leak_*` or today-aggregate column appears in the feature table. |
| `test_embedding_similarity_only_to_earlier_visible_families` | Similarity is computed against a later family. |
| `test_embedding_tag_never_plain_finetuned` | The plain `finetuned` tag (or a `finetuned_pre{Y}` with Y > test_from_year) gets selected. |

The tests were mutation-checked. Each of these deliberate bugs makes at least one test fail: dropping
the `publication_date <= t*` filter, counting all forward citations, counting the prior families'
trials at any date, ignoring the first-publication visibility rule (both in prior counts and in
embedding similarity), and using `<=` instead of `<` on priority dates.

## Deliberate leakage demonstration

`devmodel.stage._leakage_demo` retrains the same XGBoost model on the same temporal split with
deliberately leaky features added (never shipped). Results on the synthetic dataset, using the real
extract/link stage outputs (N = 5, test 2018–2021, prevalence 0.161):

| variant | test PR-AUC | Δ vs clean |
|---|---|---|
| clean (shipped) | 0.305 | 0 |
| + `families.n_jurisdictions` (today) | 0.318 | +0.013 (noise: identical to the t* value in this world) |
| + total forward citations | 0.349 | +0.045 |
| + both | 0.405 | **+0.100** |
| as-of-t* versions swapped for "today" versions | 0.394 | +0.090 |

In the synthetic world every national publication arrives within 36 months, so today's jurisdiction
count equals the t* count. Its row is a duplicated column, and its +0.013 is the noise floor of these
comparisons. The forward-citation leak is real: families average 0.59 in-set forward citations by t*
but 4.58 in total, and program families attract more of them (follow-on filings cite their seed), so
the all-time count partly encodes the outcome. The latest numbers are in
`reports/synthetic/06_devmodel.md` and `artifacts/synthetic/devmodel/metrics.json`.
