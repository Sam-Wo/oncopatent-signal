"""LLM pricing, usage accounting, spend log and the full-run cost model.

Prices are USD per million tokens, Anthropic first-party API, taken from the Claude API
reference current on 2026-10-06 (Claude Haiku 5.5: $0.10 in / $0.50 out for prompts up to
100K tokens; cache reads 0.1x input, 5-minute cache writes 1.25x input; Message Batches 50%
off). Re-check https://platform.claude.com/docs/en/about-claude/pricing before budgeting.
Override per model with ``extract.llm.pricing`` in config.yaml.
"""

from __future__ import annotations

import csv
import datetime as dt
import threading
from dataclasses import dataclass, field
from pathlib import Path

PRICING_AS_OF = "2026-10-06"

# model -> (input, output, cache_read, cache_write_5m) USD per MTok
PRICING: dict[str, tuple[float, float, float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50, 0.010, 0.125),
    "claude-sonnet-5-5": (2.00, 10.00, 0.20, 2.50),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-haiku-4-5": (1.00, 5.00, 0.10, 1.25),
}
BATCH_DISCOUNT = 0.5
SPEND_LOG_COLUMNS = ["date", "item", "category", "estimated_gb", "billed_gb", "usd"]
# Claude 5.x tokenizer: roughly 3.2 characters of English patent text per token (the newer
# tokenizer yields ~30% more tokens than older Claude models for the same text). Only used when
# no measured usage exists.
CHARS_PER_TOKEN = 3.2


def prices(model: str, overrides: dict | None = None) -> tuple[float, float, float, float]:
    if overrides and model in overrides:
        p = overrides[model]
        return float(p["input"]), float(p["output"]), float(p.get("cache_read", p["input"] * 0.1)), \
            float(p.get("cache_write", p["input"] * 1.25))
    if model not in PRICING:
        raise KeyError(f"no price for model {model!r}; add extract.llm.pricing.{model} to config.yaml")
    return PRICING[model]


def usage_cost(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0,
               overrides: dict | None = None, batch: bool = False) -> float:
    pin, pout, pcr, pcw = prices(model, overrides)
    usd = (input_tokens * pin + output_tokens * pout + cache_read * pcr + cache_write * pcw) / 1e6
    return usd * (BATCH_DISCOUNT if batch else 1.0)


@dataclass
class UsageMeter:
    """Thread-safe token/cost accumulator. ``billed_*`` counts only real API calls (not cache hits)."""

    model: str
    overrides: dict | None = None
    calls: int = 0
    cache_hits: int = 0
    failures: int = 0
    retries: int = 0              # rate-limit / overload / 5xx backoffs
    validation_retries: int = 0   # re-asks after invalid output
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    usd: float = 0.0
    per_family_input: list[int] = field(default_factory=list)   # uncached + cached input, per family
    per_family_output: list[int] = field(default_factory=list)
    per_family_user: list[int] = field(default_factory=list)    # uncached input (the user turn)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add_call(self, usage: dict) -> float:
        cost = usage_cost(self.model, usage.get("input_tokens", 0), usage.get("output_tokens", 0),
                          usage.get("cache_read_input_tokens", 0), usage.get("cache_creation_input_tokens", 0),
                          self.overrides)
        with self._lock:
            self.calls += 1
            self.input_tokens += usage.get("input_tokens", 0)
            self.output_tokens += usage.get("output_tokens", 0)
            self.cache_read_tokens += usage.get("cache_read_input_tokens", 0)
            self.cache_write_tokens += usage.get("cache_creation_input_tokens", 0)
            self.usd += cost
        return cost

    def add_family(self, usages: list[dict]) -> None:
        with self._lock:
            self.per_family_input.append(sum(u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                                             + u.get("cache_creation_input_tokens", 0) for u in usages))
            self.per_family_output.append(sum(u.get("output_tokens", 0) for u in usages))
            self.per_family_user.append(sum(u.get("input_tokens", 0) for u in usages))

    def bump(self, attr: str, n: int = 1) -> None:
        with self._lock:
            setattr(self, attr, getattr(self, attr) + n)

    def summary(self) -> dict:
        d = {f: getattr(self, f) for f in self.__dataclass_fields__ if not f.startswith(("_", "per_family"))}
        n = len(self.per_family_input)
        d["families_measured"] = n
        d["mean_input_tokens_per_family"] = sum(self.per_family_input) / n if n else None
        d["mean_output_tokens_per_family"] = sum(self.per_family_output) / n if n else None
        d["mean_user_tokens_per_family"] = sum(self.per_family_user) / n if n else None
        d["usd"] = round(self.usd, 6)
        return d


def append_spend(path: Path, item: str, usd: float, category: str = "llm", date: dt.date | None = None) -> Path:
    """Append one line to the spend log (created with a header if missing). Append-only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(SPEND_LOG_COLUMNS)
        w.writerow([(date or dt.date.today()).isoformat(), item, category, "", "", f"{usd:.4f}"])
    return path


def per_family_usd(model: str, user_tokens: float, system_tokens: float, output_tokens: float,
                   overrides: dict | None = None, batch: bool = False) -> float:
    """Steady-state cost of one family: user turn uncached, shared system prompt read from cache."""
    return usage_cost(model, int(round(user_tokens)), int(round(output_tokens)), int(round(system_tokens)), 0,
                      overrides, batch)


def cost_model(model: str, user_tokens: float, system_tokens: float, output_tokens: float, sizes: dict[str, int],
               source: str, overrides: dict | None = None, llm_fraction: float = 1.0) -> dict:
    """$ per 1k families and extrapolated totals for the given corpus sizes."""
    pin, pout, pcr, _ = prices(model, overrides)
    std = per_family_usd(model, user_tokens, system_tokens, output_tokens, overrides)
    bat = per_family_usd(model, user_tokens, system_tokens, output_tokens, overrides, batch=True)
    return {
        "model": model, "pricing_usd_per_mtok": {"input": pin, "output": pout, "cache_read": pcr},
        "pricing_as_of": PRICING_AS_OF, "token_source": source,
        "tokens_per_family": {"user_input": round(user_tokens, 1), "system_cached": round(system_tokens, 1),
                              "output": round(output_tokens, 1)},
        "llm_fraction": llm_fraction,
        "usd_per_1k_families": round(1000 * std * llm_fraction, 4),
        "usd_per_1k_families_batch": round(1000 * bat * llm_fraction, 4),
        "totals": {name: {"families": n, "usd": round(n * std * llm_fraction, 2),
                          "usd_batch": round(n * bat * llm_fraction, 2)} for name, n in sizes.items()},
    }
