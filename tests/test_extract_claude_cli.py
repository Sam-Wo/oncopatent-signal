"""Claude Code CLI backend (subscription): argument building, response wrapping, error mapping.

A fake runner stands in for subprocess.run, so no test ever shells out to the real CLI.
"""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest

from oncopatent.extract.claude_cli import (
    ClaudeCLIError,
    ClaudeCLIUnavailable,
    ClaudeCodeClient,
    UsageLimitReached,
)
from oncopatent.extract.llm import LLMExtractor, LLMSettings, output_schema

GOOD = {"targets": ["ERBB2"], "modality": "adc", "payload": "DXd", "linker": "GGFG tetrapeptide",
        "indications": ["breast cancer"], "claim_type": "composition_of_matter", "drug_codes": ["DS-8201"]}


def cli_json(structured=GOOD, is_error=False, result="", subtype="success"):
    return json.dumps({"type": "result", "subtype": subtype, "is_error": is_error, "result": result,
                       "session_id": "sess-1", "total_cost_usd": 0.0009, "structured_output": structured,
                       "usage": {"input_tokens": 2, "cache_creation_input_tokens": 900,
                                 "cache_read_input_tokens": 800, "output_tokens": 300}})


class FakeRunner:
    def __init__(self, *outputs, returncode=0):
        self.outputs = list(outputs)
        self.returncode = returncode
        self.calls = []

    def __call__(self, args, **kw):
        self.calls.append((args, kw))
        out = self.outputs.pop(0) if self.outputs else cli_json()
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(stdout=out, stderr="", returncode=self.returncode)


def kwargs(system="SYSTEM PROMPT " * 900):
    return {"model": "claude-haiku-5-5", "max_tokens": 2000,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": "<abstract>anti-HER2 ADC</abstract>"}],
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": output_schema()}}}


def test_args_use_prompt_file_schema_and_no_tools(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    run = FakeRunner()
    c = ClaudeCodeClient(runner=run)
    resp = c.messages.create(**kwargs())
    args, kw = run.calls[0]
    assert args[1] == "-p" and "--json-schema" in args and "--system-prompt-file" in args
    assert args[args.index("--tools") + 1] == "" and "--no-session-persistence" in args
    assert args[args.index("--effort") + 1] == "low"
    # long system prompt is not on the command line (Windows .cmd 8191-char limit)
    assert sum(len(a) for a in args) < 8000
    sp = args[args.index("--system-prompt-file") + 1]
    assert open(sp, encoding="utf-8").read().startswith("SYSTEM PROMPT")
    # user message on stdin; API key scrubbed so calls can never bill API credits
    assert "anti-HER2" in kw["input"] and "ANTHROPIC_API_KEY" not in kw["env"]
    assert json.loads(resp.content[0].text) == GOOD
    assert resp.usage.cache_read_input_tokens == 800 and resp.stop_reason == "end_turn"


def test_usage_limit_is_fatal_type():
    run = FakeRunner(cli_json(structured=None, is_error=True, result="Claude AI usage limit reached|1762620000"),
                     returncode=1)
    with pytest.raises(UsageLimitReached):
        ClaudeCodeClient(runner=run).messages.create(**kwargs())


def test_not_logged_in_is_unavailable():
    run = FakeRunner("Invalid API key · Please run /login", returncode=1)
    with pytest.raises(ClaudeCLIUnavailable):
        ClaudeCodeClient(runner=run).messages.create(**kwargs())


def test_timeout_and_garbage_are_per_call_errors():
    run = FakeRunner(subprocess.TimeoutExpired("claude", 1), "not json at all", returncode=2)
    c = ClaudeCodeClient(runner=run)
    with pytest.raises(ClaudeCLIError):
        c.messages.create(**kwargs())
    with pytest.raises(ClaudeCLIError):
        c.messages.create(**kwargs())


def test_extractor_end_to_end_with_cli_client_and_cache(tmp_path):
    run = FakeRunner(cli_json())
    s = LLMSettings(provider="claude_code")
    x = LLMExtractor(s, tmp_path / "cache", client=ClaudeCodeClient(runner=run))
    r = x.extract_one("F1", "An anti-HER2 antibody-drug conjugate with DXd.", ["1. An ADC comprising ..."])
    assert r.valid and r.extraction.targets == ["ERBB2"] and r.extraction.modality == "adc"
    # second call is a cache hit: no new CLI process
    r2 = x.extract_one("F1", "An anti-HER2 antibody-drug conjugate with DXd.", ["1. An ADC comprising ..."])
    assert r2.cached and len(run.calls) == 1


def test_usage_limit_aborts_run_and_rest_fall_back(tmp_path):
    limit = cli_json(structured=None, is_error=True, result="You've hit your limit · resets 5pm")
    run = FakeRunner(cli_json(), limit, returncode=0)
    x = LLMExtractor(LLMSettings(provider="claude_code", max_concurrency=1), tmp_path / "c",
                     client=ClaudeCodeClient(runner=run))
    rows = [{"family_id": f"F{i}", "abstract": f"anti-HER2 ADC number {i}", "independent_claims": ["1. ADC"],
             "title": None} for i in range(5)]
    out = x.extract_many(rows)
    assert sum(r.valid for r in out.values()) == 1
    assert x._abort and "usage limit" in x._abort.lower()
    assert len(run.calls) == 2  # stopped after the limit, did not hammer the CLI


def test_settings_from_config_provider_block():
    from oncopatent.config import load_config

    cfg = load_config(overrides={"extract.llm.provider": "claude_code", "extract.llm.claude_code.max_concurrency": 2},
                      use_env=False)
    s = LLMSettings.from_config(cfg)
    assert s.subscription and s.max_concurrency == 2 and s.cli_binary == "claude"
