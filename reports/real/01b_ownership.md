# Ownership changes (USPTO assignments, Wikidata)

_Generated 2026-11-16 16:15_

## USPTO recorded transfers

Source: BigQuery patents-public-data.uspto_oce_assignment (2016 release). 312,610 US publications looked up; 40,443 transfers
(company assignments, mergers, name changes) on **19,573 families**, latest recorded year 2017.

| conveyance | rows |
|---|---|
| assignment | 30,924 |
| namechg | 7,159 |
| merger | 2,360 |

A transfer makes the new owner a party of the family from the transfer year on (relation `assigned`).

## Wikidata company ownership

1,791 pharma/biotech organisations, 1,643 raw ownership statements ->
1,213 alias-table rows (651 entities) in `data/aliases/wikidata_affiliations.csv`;
83 edges point into hand-curated entities.

| relation | rows |
|---|---|
| self | 961 |
| subsidiary | 139 |
| acquired | 113 |

Dated edges are acquisitions (valid from the start year). Undated edges are subsidiaries (always valid)
only when child and parent share a name; otherwise the dissolution year of the child dates them, and
182 undated acquisitions without any date (34 into
hand-curated companies) are left out and listed in `data/aliases/wikidata_undated_review.csv` - add the
deal year to the hand table to use one.

## Metrics

```json
{
  "dataset": "real",
  "uspto": {
    "source": "BigQuery patents-public-data.uspto_oce_assignment (2016 release)",
    "n_us_keys": 312610,
    "n_raw_rows": 75505,
    "n_rows": 40443,
    "n_families": 19573,
    "by_conveyance": {
      "assignment": 30924,
      "namechg": 7159,
      "merger": 2360
    },
    "max_year": 2017
  },
  "wikidata": {
    "n_universe": 1791,
    "n_edges_raw": 1643,
    "n_rows": 1213,
    "by_relation": {
      "self": 961,
      "subsidiary": 139,
      "acquired": 113
    },
    "n_entities": 651,
    "n_edges_into_hand_entities": 83,
    "http_requests": 0,
    "out_file": "wikidata_affiliations.csv",
    "n_undated_left_out": 182,
    "n_undated_left_out_into_hand": 34
  }
}
```
