"""Chunked LLM runs: per-run cap with resume via cache, refusals cached once, priority order, rules cache."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd

from oncopatent.extract import rules
from oncopatent.extract import stage as xstage
from oncopatent.extract.claude_cli import ClaudeCodeClient
from oncopatent.extract.llm import CHUNK_CAP, LLMExtractor, LLMSettings

GOOD = {"targets": ["ERBB2"], "modality": "adc", "payload": "DXd", "linker": None,
        "indications": ["breast cancer"], "claim_type": "composition_of_matter", "drug_codes": []}


def cli_out(structured=GOOD, result="", is_error=False):
    return json.dumps({"type": "result", "subtype": "success", "is_error": is_error, "result": result,
                       "session_id": "s", "total_cost_usd": 0.0005, "structured_output": structured,
                       "usage": {"input_tokens": 2, "cache_read_input_tokens": 900, "output_tokens": 200}})


class Runner:
    def __init__(self, fn=None):
        self.calls = 0
        self.fn = fn or (lambda user: cli_out())

    def __call__(self, args, **kw):
        self.calls += 1
        return SimpleNamespace(stdout=self.fn(kw["input"]), stderr="", returncode=0)


def rows(n):
    return [{"family_id": f"F{i}", "abstract": f"anti-HER2 ADC variant {i}", "independent_claims": ["1. An ADC."],
             "title": None} for i in range(n)]


def extractor(tmp_path, runner, cap=None):
    s = LLMSettings(provider="claude_code", max_concurrency=1, max_new_per_run=cap)
    return LLMExtractor(s, tmp_path / "cache", client=ClaudeCodeClient(runner=runner))


def test_chunk_cap_then_resume_from_cache(tmp_path):
    run1 = Runner()
    out = extractor(tmp_path, run1, cap=2).extract_many(rows(5))
    assert run1.calls == 2 and sum(r.valid for r in out.values()) == 2
    assert sum(r.error == CHUNK_CAP for r in out.values()) == 3
    run2 = Runner()
    out2 = extractor(tmp_path, run2, cap=2).extract_many(rows(5))
    assert run2.calls == 2  # cache hits are free; the next two families are new
    assert sum(r.valid for r in out2.values()) == 4 and sum(r.cached for r in out2.values()) == 2


def test_policy_refusal_is_cached_and_never_resent(tmp_path):
    refuse = "API Error: Haiku 5.5 can't help with this. Learn more: https://www.anthropic.com/legal/aup"
    run1 = Runner(lambda user: cli_out(structured=None, result=refuse, is_error=True) if "variant 1" in user
                  else cli_out())
    out = extractor(tmp_path, run1).extract_many(rows(3))
    assert not out["F1"].valid and out["F1"].attempts == 1 and out["F1"].error.startswith("model declined")
    assert out["F0"].valid and out["F2"].valid  # a refusal is per family, not fatal for the run
    run2 = Runner()
    out2 = extractor(tmp_path, run2).extract_many(rows(3))
    assert run2.calls == 0 and out2["F1"].cached and not out2["F1"].valid


def test_priority_order_tiers_and_is_deterministic():
    fams = pd.DataFrame({"family_id": ["a", "b", "c", "d", "e"],
                         "claims": [None, "1. A compound.", None, "1. X.", None]})
    rr = [{"family_id": "a", "drug_codes": [], "targets": []},
          {"family_id": "b", "drug_codes": [], "targets": []},
          {"family_id": "c", "drug_codes": ["DS-8201"], "targets": []},
          {"family_id": "d", "drug_codes": [], "targets": []},
          {"family_id": "e", "drug_codes": [], "targets": ["EGFR"]}]
    order = xstage.priority_order(list("abcde"), rr, fams, seed=1)
    assert set(order[:2]) == {"c", "e"} and set(order[2:4]) == {"b", "d"} and order[4] == "a"
    assert order == xstage.priority_order(list("abcde"), rr, fams, seed=1)


def test_rules_pass_is_reused_until_inputs_change(tmp_path, monkeypatch):
    fams = pd.DataFrame({"family_id": ["F1", "F2"], "title": ["t", "u"],
                         "abstract": ["An anti-HER2 antibody for breast cancer.", "A KRAS G12C inhibitor."],
                         "claims": [None, None], "independent_claims": [[], []]})
    rcfg = rules.RulesConfig()
    calls = []
    real = xstage.run_rules
    monkeypatch.setattr(xstage, "run_rules", lambda f, c: calls.append(len(f)) or real(f, c))
    r1, d1 = xstage.run_rules_cached(fams, rcfg, tmp_path)
    r2, d2 = xstage.run_rules_cached(fams, rcfg, tmp_path)
    assert calls == [2] and len(r2) == 2 and list(d2.family_id) == ["F1", "F2"]
    assert xstage.to_contract(r1).equals(xstage.to_contract(r2))
    # rows read back from the parquet cache carry numpy arrays; priority ordering must accept them
    order = xstage.priority_order(["F1", "F2"], r2, fams, seed=0)
    assert sorted(order) == ["F1", "F2"]
    fams.loc[1, "abstract"] = "A PD-1 antibody."
    xstage.run_rules_cached(fams, rcfg, tmp_path)
    assert calls == [2, 2]  # changed text invalidates the cache


def test_refusal_summary_counts_rate_and_themes():
    fams = pd.DataFrame({"family_id": ["a", "b", "c"],
                         "title": ["Shiga toxin A subunit effector", "Oncolytic vaccinia virus", "A KRAS inhibitor"],
                         "abstract": ["For cancer.", None, "For tumours."]})
    out = pd.DataFrame({"family_id": ["a", "b", "c"], "modality": ["other", "vaccine", "small_molecule"]})
    s = xstage.refusal_summary(["b", "a"], out, fams, answered=200)
    assert s["n"] == 2 and s["rate"] == 0.01
    assert s["themes"]["toxin"] == 0.5 and s["themes"]["oncolytic"] == 0.5 and s["themes"]["mentions cancer or tumour"] == 0.5
    assert s["rules_modality"] == {"other": 1, "vaccine": 1} and s["examples"][0].startswith("Shiga")
