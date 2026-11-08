"""LLM extractor with a fake Anthropic client (no network, no API key)."""

import json
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from oncopatent.extract import costs
from oncopatent.extract.llm import (
    InvalidOutput,
    LLMExtractor,
    LLMSettings,
    api_key_available,
    load_prompt,
    normalize_output,
    output_schema,
)
from oncopatent.vocab import CLAIM_TYPES, MODALITIES

GOOD = {"targets": ["HER2"], "modality": "adc", "payload": "deruxtecan", "linker": "GGFG",
        "indications": ["HER2-low breast cancer"], "claim_type": "method_of_use", "drug_codes": ["ds-8201a"]}
ABSTRACT = "Use of trastuzumab deruxtecan (DS-8201a) in HER2-low breast cancer."
CLAIMS = ["A method of treating breast cancer comprising administering trastuzumab deruxtecan."]


def resp(payload, stop="end_turn", inp=300, out=120, cr=2500, cw=0, thinking=True):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    blocks = ([SimpleNamespace(type="thinking", thinking="", signature="sig")] if thinking else []) + \
        [SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(content=blocks, stop_reason=stop, id="msg_test",
                           usage=SimpleNamespace(input_tokens=inp, output_tokens=out, cache_read_input_tokens=cr,
                                                 cache_creation_input_tokens=cw))


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        r = self.responses.pop(0) if self.responses else resp(GOOD)
        if isinstance(r, Exception):
            raise r
        return r


def _err(cls, status, headers=None):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx.Response(status, request=req, headers=headers or {}), body=None)


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)


def make(tmp_path, client, **kw):
    s = LLMSettings(**{"backoff_base_s": 0.0, **kw})
    sleeps = []
    return LLMExtractor(s, tmp_path / "cache", client=client, sleep=sleeps.append), sleeps


# ----------------------------------------------------------------------------- prompt / request shape
def test_prompt_loads_and_fills_vocab():
    p = load_prompt("v1")
    assert "{{" not in p.system and all(m in p.system for m in MODALITIES)
    assert "{{ABSTRACT}}" in p.user_template
    user = p.render_user("an <abstract>", ["claim one", "claim two"])
    assert "&lt;abstract&gt;" in user and user.count("<claim>") == 2


def test_request_kwargs_cache_control_schema_and_no_temperature(tmp_path):
    fake = FakeClient([resp(GOOD)])
    x, _ = make(tmp_path, fake)
    x.extract_one("F1", ABSTRACT, CLAIMS, title="SECRET TITLE")
    kw = fake.calls[0]
    assert kw["model"] == "claude-haiku-5-5"
    assert "temperature" not in kw and "top_p" not in kw
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["output_config"]["effort"] == "low"
    user = kw["messages"][0]["content"]
    assert ABSTRACT.split()[0] in user and CLAIMS[0][:20] in user
    assert "SECRET TITLE" not in user          # spec: abstract + independent claims only
    assert "thinking" not in kw                 # adaptive (the model default)


def test_output_schema_matches_vocab():
    s = output_schema()
    assert s["additionalProperties"] is False and set(s["required"]) == set(s["properties"])
    assert s["properties"]["modality"]["enum"] == MODALITIES
    assert s["properties"]["claim_type"]["enum"] == CLAIM_TYPES


def test_thinking_disabled_option(tmp_path):
    fake = FakeClient([resp(GOOD)])
    x, _ = make(tmp_path, fake, thinking="disabled")
    x.extract_one("F1", ABSTRACT, CLAIMS)
    assert fake.calls[0]["thinking"] == {"type": "disabled"}


# ----------------------------------------------------------------------------- normalisation
def test_normalize_output_maps_onto_vocab():
    e = normalize_output(GOOD)
    assert e.targets == ["ERBB2"]
    assert e.payload == "DXd" and e.linker == "GGFG tetrapeptide"
    assert e.indications == ["breast cancer"]
    assert e.drug_codes == ["DS-8201"]


@pytest.mark.parametrize("bad", [{}, {k: v for k, v in GOOD.items() if k != "targets"}, {**GOOD, "notes": "x"}])
def test_normalize_output_requires_exact_fields(bad):
    with pytest.raises(InvalidOutput):
        normalize_output(bad)


def test_normalize_output_drops_adc_parts_for_non_adc():
    e = normalize_output({**GOOD, "modality": "mab"})
    assert e.payload is None and e.linker is None


# ----------------------------------------------------------------------------- cache
def test_cache_miss_then_hit(tmp_path):
    fake = FakeClient([resp(GOOD)])
    x, _ = make(tmp_path, fake)
    r = x.extract_one("F1", ABSTRACT, CLAIMS)
    assert r.valid and not r.cached and len(fake.calls) == 1
    path = tmp_path / "cache" / "F1__v1__claude-haiku-5-5.json"
    assert path.exists()
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["valid"] and rec["family_id"] == "F1" and rec["usage"][0]["input_tokens"] == 300

    fake2 = FakeClient([])
    x2, _ = make(tmp_path, fake2)
    r2 = x2.extract_one("F1", ABSTRACT, CLAIMS)
    assert r2.cached and r2.valid and r2.extraction == r.extraction
    assert fake2.calls == [] and x2.meter.usd == 0.0 and x2.meter.cache_hits == 1


def test_cache_invalidated_by_changed_input(tmp_path):
    x, _ = make(tmp_path, FakeClient([resp(GOOD)]))
    x.extract_one("F1", ABSTRACT, CLAIMS)
    fake = FakeClient([resp(GOOD)])
    x2, _ = make(tmp_path, fake)
    r = x2.extract_one("F1", ABSTRACT + " Amended.", CLAIMS)
    assert not r.cached and len(fake.calls) == 1


def test_cache_only_mode_without_key(tmp_path):
    assert not api_key_available()
    x = LLMExtractor(LLMSettings(), tmp_path / "cache")  # no client, no key
    assert x.client is None
    r = x.extract_one("F9", ABSTRACT, CLAIMS)
    assert not r.valid and "no LLM provider" in r.error and r.attempts == 0
    assert not (tmp_path / "cache" / "F9__v1__claude-haiku-5-5.json").exists()


# ----------------------------------------------------------------------------- validation retry
def test_validation_retry_then_success(tmp_path):
    fake = FakeClient([resp("not json at all"), resp({**GOOD, "modality": "antibody"}), resp(GOOD)])
    x, _ = make(tmp_path, fake)
    r = x.extract_one("F2", ABSTRACT, CLAIMS)
    assert r.valid and r.attempts == 3 and len(fake.calls) == 3
    assert x.meter.validation_retries == 2 and x.meter.calls == 3
    assert "rejected" in fake.calls[1]["messages"][0]["content"]


def test_validation_gives_up_and_caches_failure(tmp_path):
    fake = FakeClient([resp({**GOOD, "claim_type": "x"})] * 3)
    x, _ = make(tmp_path, fake, max_validation_retries=2)
    r = x.extract_one("F4", ABSTRACT, CLAIMS)
    assert not r.valid and r.attempts == 3 and x.meter.failures == 1
    rec = json.loads((tmp_path / "cache" / "F4__v1__claude-haiku-5-5.json").read_text(encoding="utf-8"))
    assert rec["valid"] is False and len(rec["responses"]) == 3
    # rerun: the cached failure is reused (no new spend) unless retry_invalid_cached is set
    fake2 = FakeClient([resp(GOOD)])
    x2, _ = make(tmp_path, fake2)
    assert not x2.extract_one("F4", ABSTRACT, CLAIMS).valid and fake2.calls == []
    x3, _ = make(tmp_path, fake2, retry_invalid_cached=True)
    assert x3.extract_one("F4", ABSTRACT, CLAIMS).valid and len(fake2.calls) == 1


def test_truncation_retries_with_more_tokens(tmp_path):
    fake = FakeClient([resp('{"targets": ["HER', stop="max_tokens"), resp(GOOD)])
    x, _ = make(tmp_path, fake, max_tokens=1000)
    r = x.extract_one("F5", ABSTRACT, CLAIMS)
    assert r.valid and fake.calls[1]["max_tokens"] == 2000


def test_refusal_is_not_retried(tmp_path):
    fake = FakeClient([resp("", stop="refusal")])
    x, _ = make(tmp_path, fake)
    r = x.extract_one("F6", ABSTRACT, CLAIMS)
    assert not r.valid and len(fake.calls) == 1 and "refusal" in r.error


# ----------------------------------------------------------------------------- cost accounting
def test_cost_accounting_matches_pricing(tmp_path):
    fake = FakeClient([resp(GOOD, inp=400, out=150, cr=2500, cw=0), resp(GOOD, inp=200, out=100, cr=0, cw=2500)])
    x, _ = make(tmp_path, fake)
    x.extract_one("A", ABSTRACT, CLAIMS)
    x.extract_one("B", ABSTRACT + " b", CLAIMS)
    pin, pout, pcr, pcw = costs.PRICING["claude-haiku-5-5"]
    expected = (400 * pin + 150 * pout + 2500 * pcr + 200 * pin + 100 * pout + 2500 * pcw) / 1e6
    assert x.meter.usd == pytest.approx(expected)
    s = x.meter.summary()
    assert s["calls"] == 2 and s["families_measured"] == 2
    assert s["mean_user_tokens_per_family"] == 300 and s["mean_output_tokens_per_family"] == 125
    assert s["mean_input_tokens_per_family"] == pytest.approx((2900 + 2700) / 2)


def test_budget_cap_stops_further_calls(tmp_path):
    fake = FakeClient([resp(GOOD, inp=10_000_000, out=0, cr=0)] + [resp(GOOD)] * 5)
    x, _ = make(tmp_path, fake, max_usd=0.5)
    rows = [{"family_id": f"F{i}", "abstract": f"{ABSTRACT} {i}", "independent_claims": CLAIMS} for i in range(4)]
    out = x.extract_many(rows)
    assert len(fake.calls) == 1                       # $1.00 spent > $0.50 cap
    assert out["F0"].valid and not any(out[f"F{i}"].valid for i in range(1, 4))


def test_spend_log_append_only(tmp_path):
    p = tmp_path / "docs" / "spend_log.csv"
    costs.append_spend(p, "pilot, 500 calls", 0.1234)
    costs.append_spend(p, "second", 1.0)
    lines = p.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == ",".join(costs.SPEND_LOG_COLUMNS)
    assert len(lines) == 3 and '"pilot, 500 calls"' in lines[1] and lines[1].endswith(",llm,,,0.1234")


def test_cost_model_extrapolation():
    m = costs.cost_model("claude-haiku-5-5", user_tokens=1000, system_tokens=2000, output_tokens=200,
                         sizes={"x": 300_000}, source="test")
    per = (1000 * 0.10 + 200 * 0.50 + 2000 * 0.01) / 1e6
    assert m["usd_per_1k_families"] == pytest.approx(1000 * per, abs=1e-4)
    assert m["totals"]["x"]["usd"] == pytest.approx(300_000 * per, abs=0.01)
    assert m["totals"]["x"]["usd_batch"] == pytest.approx(150_000 * per, abs=0.01)


# ----------------------------------------------------------------------------- backoff / fatal errors / concurrency
def test_rate_limit_backoff_honours_retry_after(tmp_path):
    fake = FakeClient([_err(anthropic.RateLimitError, 429, {"retry-after": "7"}),
                       _err(anthropic.InternalServerError, 500), resp(GOOD)])
    x, sleeps = make(tmp_path, fake)
    r = x.extract_one("F7", ABSTRACT, CLAIMS)
    assert r.valid and len(fake.calls) == 3 and x.meter.retries == 2
    assert sleeps[0] >= 7


def test_rate_limit_exhausted_is_contained(tmp_path):
    fake = FakeClient([_err(anthropic.RateLimitError, 429)] * 3)
    x, _ = make(tmp_path, fake, max_backoff_retries=2)
    out = x.extract_many([{"family_id": "F8", "abstract": ABSTRACT, "independent_claims": CLAIMS}])
    assert not out["F8"].valid and "RateLimitError" in out["F8"].error


def test_auth_error_aborts_run(tmp_path):
    fake = FakeClient([_err(anthropic.AuthenticationError, 401)] + [resp(GOOD)] * 5)
    x, _ = make(tmp_path, fake)
    rows = [{"family_id": f"F{i}", "abstract": f"{ABSTRACT} {i}", "independent_claims": CLAIMS} for i in range(5)]
    out = x.extract_many(rows)
    assert len(fake.calls) == 1 and not any(r.valid for r in out.values())


def test_extract_many_concurrent_all_valid(tmp_path):
    fake = FakeClient([resp(GOOD) for _ in range(20)])
    x, _ = make(tmp_path, fake, max_concurrency=4)
    rows = [{"family_id": f"F{i}", "abstract": f"{ABSTRACT} {i}", "independent_claims": CLAIMS} for i in range(20)]
    out = x.extract_many(rows)
    assert len(out) == 20 and all(r.valid for r in out.values()) and x.meter.calls == 20
    assert len(list((tmp_path / "cache").glob("*.json"))) == 20
