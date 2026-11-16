"""LLM extractor (Anthropic Messages API) with on-disk cache, validation retry, bounded
concurrency, rate-limit backoff and cost accounting.

Request shape (see docs/extraction.md):

* ``system``: the versioned prompt (``prompts/<version>.md``), identical for every patent, sent
  as a text block with ``cache_control: ephemeral`` so every request after the first reads it
  from the prompt cache (0.1x input price; Claude Haiku 5.5 caches prefixes of >= 512 tokens).
* ``messages``: one user turn with the abstract and independent claims only (spec 4.2; no
  description, no title by default).
* ``output_config``: ``format`` = JSON schema of the extraction (structured outputs, so the
  response is schema-valid JSON) and ``effort`` (default ``low``).
* No ``temperature``: Claude Haiku 5.5 rejects non-default sampling parameters (HTTP 400).

Every response is validated with ``schemas.PatentExtraction``. Invalid output (bad JSON, schema
violation, truncation at max_tokens) is retried up to ``max_validation_retries`` times with the
validation error appended to the user turn. Raw responses are cached at
``paths.extraction_cache / f"{family_id}__{prompt_version}__{model}.json"``; a cache hit costs
nothing. Without an API key the extractor runs in cache-only mode: cached families are served,
everything else is left to the rules fallback by the stage.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from oncopatent import textmatch as tm
from oncopatent.extract.costs import UsageMeter
from oncopatent.schemas import PatentExtraction
from oncopatent.vocab import ADC_LINKERS, ADC_PAYLOADS, CLAIM_TYPES, INDICATIONS, MODALITIES

log = logging.getLogger(__name__)

PROMPT_DIR = Path(__file__).parent / "prompts"
API_KEY_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


# ----------------------------------------------------------------------------- prompt
@dataclass(frozen=True)
class Prompt:
    version: str
    system: str
    user_template: str

    @property
    def sha(self) -> str:
        return hashlib.sha256((self.system + "\x00" + self.user_template).encode()).hexdigest()[:16]

    def render_user(self, abstract: str | None, independent_claims, title: str | None = None) -> str:
        claims = [str(c).strip() for c in (list(independent_claims) if independent_claims is not None else [])
                  if str(c).strip()]
        claims_xml = "\n".join(f"<claim>{_xml_escape(c)}</claim>" for c in claims) or "<claim></claim>"
        user = (self.user_template.replace("{{ABSTRACT}}", _xml_escape(abstract or ""))
                .replace("{{CLAIMS}}", claims_xml))
        if title:
            user = f"<title>{_xml_escape(title)}</title>\n" + user
        return user.strip()


def _xml_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def load_prompt(version: str) -> Prompt:
    path = PROMPT_DIR / f"{version}.md"
    if not path.exists():
        raise FileNotFoundError(f"prompt {version!r} not found at {path}")
    raw = path.read_text(encoding="utf-8")
    raw = re.sub(r"<!--.*?-->", "", raw, flags=re.DOTALL)
    if "=== SYSTEM ===" not in raw or "=== USER ===" not in raw:
        raise ValueError(f"{path} must contain '=== SYSTEM ===' and '=== USER ===' markers")
    system = raw.split("=== SYSTEM ===", 1)[1].split("=== USER ===", 1)[0].strip()
    user = raw.split("=== USER ===", 1)[1].strip()
    fills = {
        "{{MODALITIES}}": ", ".join(MODALITIES),
        "{{CLAIM_TYPES}}": ", ".join(CLAIM_TYPES),
        "{{INDICATIONS}}": "; ".join(INDICATIONS),
        "{{PAYLOADS}}": "; ".join(ADC_PAYLOADS),
        "{{LINKERS}}": "; ".join(ADC_LINKERS),
    }
    for k, v in fills.items():
        system = system.replace(k, v)
    return Prompt(version=version, system=system, user_template=user)


def output_schema() -> dict:
    """JSON schema for structured outputs (all fields required, no extras)."""
    nullable = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    strings = {"type": "array", "items": {"type": "string"}}
    return {
        "type": "object",
        "properties": {
            "targets": strings,
            "modality": {"type": "string", "enum": list(MODALITIES)},
            "payload": nullable,
            "linker": nullable,
            "indications": strings,
            "claim_type": {"type": "string", "enum": list(CLAIM_TYPES)},
            "drug_codes": strings,
        },
        "required": list(REQUIRED_FIELDS),
        "additionalProperties": False,
    }


# ----------------------------------------------------------------------------- parsing / normalisation
class InvalidOutput(ValueError):
    pass


REQUIRED_FIELDS = ("targets", "modality", "payload", "linker", "indications", "claim_type", "drug_codes")


def _parse_json(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    if not t.startswith("{"):
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if not m:
            raise InvalidOutput("no JSON object in response")
        t = m.group(0)
    try:
        obj = json.loads(t)
    except json.JSONDecodeError as e:
        raise InvalidOutput(f"invalid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise InvalidOutput("JSON is not an object")
    return obj


def _canon(value: str | None, table: dict, finder) -> str | None:
    if value is None or not str(value).strip():
        return None
    v = str(value).strip()
    for k in table:
        if k.lower() == v.lower():
            return k
    return finder(v) or v


def _canon_indication(v: str) -> str:
    for k in INDICATIONS:
        if k.lower() == v.strip().lower():
            return k
    found = tm.find_indications(v)
    return found[0] if found else v.strip().lower()


def normalize_codes(raw) -> list[str]:
    """Upper case, trailing form letter dropped ("DS-8201a" -> "DS-8201"), must contain a digit, deduplicated."""
    codes, seen = [], set()
    for c in raw:
        c = str(c).strip()
        c = re.sub(r"(?<=\d)[a-z]$", "", c).upper()
        if not c or not re.search(r"\d", c) or tm.normalize_code(c) in seen:
            continue
        seen.add(tm.normalize_code(c))
        codes.append(c)
    return codes


def normalize_output(obj: dict) -> PatentExtraction:
    """Validate (Pydantic) and map free-text values onto the shared vocabulary.

    All seven fields must be present: PatentExtraction has defaults, so without this check an empty
    or truncated object would silently validate as "no targets, modality other".
    """
    missing = [k for k in REQUIRED_FIELDS if k not in obj]
    if missing:
        raise InvalidOutput(f"missing fields: {missing}")
    extra = [k for k in obj if k not in REQUIRED_FIELDS]
    if extra:
        raise InvalidOutput(f"unexpected fields: {extra}")
    try:
        ext = PatentExtraction.model_validate(obj)
    except ValidationError as e:
        raise InvalidOutput(f"schema validation failed: {e.errors()[:3]}") from e
    inds = list(dict.fromkeys(_canon_indication(i) for i in ext.indications if str(i).strip()))
    codes = normalize_codes(ext.drug_codes)
    return PatentExtraction(
        targets=ext.targets, modality=ext.modality,
        payload=_canon(ext.payload, ADC_PAYLOADS, tm.find_payload),
        linker=_canon(ext.linker, ADC_LINKERS, tm.find_linker),
        indications=inds, claim_type=ext.claim_type, drug_codes=codes,
    )


# ----------------------------------------------------------------------------- config
@dataclass
class LLMSettings:
    provider: str = "anthropic"         # anthropic (API key, billed) | claude_code (Claude subscription via `claude -p`)
    model: str = "claude-haiku-5-5"
    prompt_version: str = "v1"
    max_tokens: int = 2000
    effort: str | None = "low"
    thinking: str = "adaptive"          # adaptive | disabled
    structured_output: bool = True
    include_title: bool = False
    max_concurrency: int = 8
    max_validation_retries: int = 2
    max_backoff_retries: int = 6
    backoff_base_s: float = 2.0
    backoff_max_s: float = 60.0
    timeout_s: float = 120.0
    max_usd: float | None = 25.0        # hard stop for one stage run (real spend, not cache hits)
    max_new_per_run: int | None = None  # chunked runs: at most this many families sent to the LLM per run
    retry_invalid_cached: bool = False
    pricing: dict | None = None
    cli_binary: str = "claude"          # claude_code provider: CLI executable
    cli_timeout_s: float = 180.0
    cli_max_concurrency: int = 3        # each call is a CLI process; keep low to respect subscription limits

    @classmethod
    def from_config(cls, cfg) -> LLMSettings:
        e = cfg.get("extract", {}) or {}
        llm = e.get("llm", {}) or {}
        s = cls(prompt_version=str(e.get("prompt_version", "v1")))
        for k in cls.__dataclass_fields__:
            if k in llm and k != "prompt_version":
                setattr(s, k, llm[k])
        cc = llm.get("claude_code") or {}
        for src, dst in (("binary", "cli_binary"), ("timeout_s", "cli_timeout_s"), ("max_concurrency", "cli_max_concurrency")):
            if src in cc:
                setattr(s, dst, cc[src])
        if s.provider == "claude_code":
            s.max_concurrency = int(s.cli_max_concurrency)
        return s

    @property
    def subscription(self) -> bool:
        """True when calls go through the Claude subscription (no per-token billing)."""
        return self.provider == "claude_code"


def api_key_available() -> bool:
    return any(os.environ.get(k) for k in API_KEY_ENV)


def llm_available(settings: LLMSettings) -> bool:
    """Can the configured provider make real calls?"""
    if settings.provider == "claude_code":
        from oncopatent.extract.claude_cli import cli_available

        return cli_available(settings.cli_binary)
    return api_key_available()


# ----------------------------------------------------------------------------- extractor
@dataclass
class LLMResult:
    family_id: str
    extraction: PatentExtraction | None
    valid: bool
    cached: bool
    attempts: int = 0
    error: str | None = None
    usage: list[dict] = field(default_factory=list)


class BudgetExceeded(RuntimeError):
    pass


CHUNK_CAP = "chunk cap reached (extract.llm.max_new_per_run); continues in the next run"


class LLMExtractor:
    def __init__(self, settings: LLMSettings, cache_dir: Path, client=None, sleep=time.sleep):
        self.s = settings
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.prompt = load_prompt(settings.prompt_version)
        self.meter = UsageMeter(settings.model, settings.pricing)
        self._sleep = sleep
        self._abort: str | None = None
        self._lock = threading.Lock()
        self._started = 0  # families sent to the LLM this run (cache hits excluded)
        if client is None and settings.provider == "claude_code" and llm_available(settings):
            from oncopatent.extract.claude_cli import ClaudeCodeClient

            client = ClaudeCodeClient(settings.cli_binary, settings.cli_timeout_s, settings.effort)
            log.info("LLM provider: Claude Code CLI (subscription); concurrency %d", settings.max_concurrency)
        elif client is None and settings.provider != "claude_code" and api_key_available():
            import anthropic

            client = anthropic.Anthropic(max_retries=0, timeout=settings.timeout_s)  # we own retries/backoff
        self.client = client

    # ---- task hooks (a subclass extracts something else: extract.trials.TrialLLMExtractor)
    id_field = "family_id"

    def render_row(self, r: dict) -> str:
        return self.prompt.render_user(r.get("abstract"), r.get("independent_claims"),
                                       r.get("title") if self.s.include_title else None)

    def schema(self) -> dict:
        return output_schema()

    def normalize(self, obj: dict):
        return normalize_output(obj)

    # ---- cache
    def cache_path(self, family_id: str) -> Path:
        safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", self.s.model)
        return self.cache_dir / f"{family_id}__{self.s.prompt_version}__{safe_model}.json"

    def _input_sha(self, user: str) -> str:
        return hashlib.sha256((self.prompt.sha + user).encode()).hexdigest()[:16]

    def _read_cache(self, family_id: str, input_sha: str) -> dict | None:
        p = self.cache_path(family_id)
        if not p.exists():
            return None
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.warning("unreadable cache file %s - ignoring", p)
            return None
        if rec.get("input_sha") != input_sha:
            log.debug("cache %s is for different input text/prompt - treating as miss", p.name)
            return None
        return rec

    def _write_cache(self, family_id: str, rec: dict) -> None:
        p = self.cache_path(family_id)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)

    # ---- request
    def request_kwargs(self, user: str) -> dict:
        kw: dict = {
            "model": self.s.model,
            "max_tokens": int(self.s.max_tokens),
            "system": [{"type": "text", "text": self.prompt.system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user}],
        }
        oc: dict = {}
        if self.s.effort:
            oc["effort"] = self.s.effort
        if self.s.structured_output:
            oc["format"] = {"type": "json_schema", "schema": self.schema()}
        if oc:
            kw["output_config"] = oc
        if self.s.thinking == "disabled":
            kw["thinking"] = {"type": "disabled"}
        return kw

    def _call(self, kwargs: dict):
        """messages.create with exponential backoff on 429 / 529 / 5xx / connection errors."""
        import anthropic

        for attempt in range(self.s.max_backoff_retries + 1):
            try:
                return self.client.messages.create(**kwargs)
            except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as e:
                status = getattr(e, "status_code", None)
                if attempt >= self.s.max_backoff_retries:
                    raise
                delay = min(self.s.backoff_base_s * 2 ** attempt, self.s.backoff_max_s) * (0.5 + random.random())
                retry_after = None
                resp = getattr(e, "response", None)
                if resp is not None:
                    try:
                        retry_after = float(resp.headers.get("retry-after"))
                    except (TypeError, ValueError):
                        retry_after = None
                if retry_after:
                    delay = max(delay, retry_after)
                self.meter.bump("retries")
                log.info("API %s (%s); backing off %.1fs (attempt %d/%d)", type(e).__name__, status, delay,
                         attempt + 1, self.s.max_backoff_retries)
                self._sleep(delay)
            except anthropic.APIStatusError as e:
                if getattr(e, "status_code", None) == 529:  # overloaded (OverloadedError on some SDKs)
                    if attempt >= self.s.max_backoff_retries:
                        raise
                    self.meter.bump("retries")
                    self._sleep(min(self.s.backoff_base_s * 2 ** attempt, self.s.backoff_max_s))
                    continue
                raise
        raise RuntimeError("unreachable")

    @staticmethod
    def _usage_dict(resp) -> dict:
        u = getattr(resp, "usage", None)
        if u is None:
            return {}
        return {k: int(getattr(u, k, 0) or 0) for k in
                ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}

    @staticmethod
    def _text(resp) -> str:
        return "".join(getattr(b, "text", "") for b in (getattr(resp, "content", None) or [])
                       if getattr(b, "type", None) == "text")

    # ---- one family
    def extract_one(self, family_id: str, abstract: str | None, independent_claims, title: str | None = None) -> LLMResult:
        return self.extract_user(family_id, self.render_row(
            {"family_id": family_id, "abstract": abstract, "independent_claims": independent_claims, "title": title}))

    def extract_user(self, family_id: str, user: str) -> LLMResult:
        """One item (a family, or a trial for a subclass) given its rendered user turn."""
        isha = self._input_sha(user)
        rec = self._read_cache(family_id, isha)
        if rec is not None and (rec.get("valid") or not self.s.retry_invalid_cached):
            self.meter.bump("cache_hits")
            self.meter.add_family(rec.get("usage", []))
            if not rec.get("valid"):
                return LLMResult(family_id, None, False, True, rec.get("attempts", 0), rec.get("error"), rec.get("usage", []))
            try:
                ext = self.normalize(_parse_json(rec["raw_text"]))
                return LLMResult(family_id, ext, True, True, rec.get("attempts", 1), None, rec.get("usage", []))
            except InvalidOutput as e:  # normaliser changed since caching: re-request below
                log.warning("cached response for %s no longer validates (%s) - re-requesting", family_id, e)
        if self.client is None:
            return LLMResult(family_id, None, False, False, 0, "no LLM provider available (cache-only mode)")
        if self._abort:
            return LLMResult(family_id, None, False, False, 0, self._abort)
        if self.s.max_new_per_run is not None:
            with self._lock:
                if self._started >= int(self.s.max_new_per_run):
                    return LLMResult(family_id, None, False, False, 0, CHUNK_CAP)
                self._started += 1

        kwargs = self.request_kwargs(user)
        attempts, usages, raws, error, ext = 0, [], [], None, None
        for _ in range(self.s.max_validation_retries + 1):
            attempts += 1
            resp = self._call(kwargs)
            u = self._usage_dict(resp)
            usages.append(u)
            cost = self.meter.add_call(u)
            text = self._text(resp)
            stop = getattr(resp, "stop_reason", None)
            raws.append({"text": text, "stop_reason": stop, "usage": u, "usd": cost,
                         "request_id": getattr(resp, "_request_id", None) or getattr(resp, "id", None)})
            try:
                if stop == "refusal":
                    raise InvalidOutput("model declined (stop_reason=refusal)")
                if stop == "max_tokens":
                    raise InvalidOutput(f"truncated at max_tokens={kwargs['max_tokens']}")
                ext = self.normalize(_parse_json(text))
                error = None
                break
            except InvalidOutput as e:
                error = str(e)
                self.meter.bump("validation_retries")
                if stop == "refusal":
                    break
                note = (f"\n\nA previous answer to this request was rejected: {error}. "
                        "Return one JSON object with exactly the required fields.")
                kwargs = {**kwargs, "messages": [{"role": "user", "content": user + note}]}
                if stop == "max_tokens":
                    kwargs["max_tokens"] = int(kwargs["max_tokens"] * 2)
            self._check_budget()
        valid = ext is not None
        if not valid:
            self.meter.bump("failures")
        self.meter.add_family(usages)
        self._write_cache(family_id, {
            "family_id": family_id, "prompt_version": self.s.prompt_version, "model": self.s.model,
            "prompt_sha": self.prompt.sha, "input_sha": isha, "created": dt.datetime.now().isoformat(timespec="seconds"),
            "valid": valid, "attempts": attempts, "error": error,
            "raw_text": raws[-1]["text"] if raws else "", "responses": raws, "usage": usages,
            "usd": round(sum(r["usd"] for r in raws), 8),
        })
        self._check_budget()
        return LLMResult(family_id, ext, valid, False, attempts, error, usages)

    def _check_budget(self) -> None:
        if self.s.max_usd is not None and self.meter.usd >= float(self.s.max_usd) and not self._abort:
            with self._lock:
                self._abort = f"budget extract.llm.max_usd={self.s.max_usd} reached"
            log.warning("LLM spend %.4f USD reached the cap %.2f; remaining families fall back to rules",
                        self.meter.usd, float(self.s.max_usd))

    # ---- many families
    _FATAL = ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError",
              "UsageLimitReached", "ClaudeCLIUnavailable")

    def _safe(self, r: dict) -> LLMResult:
        fid = r[self.id_field]
        try:
            return self.extract_user(fid, self.render_row(r))
        except Exception as e:  # noqa: BLE001 - one bad family must not kill the run
            msg = f"{type(e).__name__}: {e}"
            if type(e).__name__ in self._FATAL:
                with self._lock:
                    if not self._abort:
                        self._abort = msg
                        log.error("LLM extraction aborted (%s); remaining families fall back to rules", msg)
            else:
                log.warning("LLM extraction failed for %s: %s", fid, msg)
            return LLMResult(fid, None, False, False, 0, msg)

    def extract_many(self, rows: list[dict]) -> dict[str, LLMResult]:
        """rows: dicts with family_id, abstract, independent_claims, title. Bounded concurrency."""
        out: dict[str, LLMResult] = {}
        rest = list(rows)
        t0 = time.time()
        step = 100 if len(rows) <= 5000 else 500  # counted in new calls; cache hits and capped rows are not progress
        new = 0
        # serial until the first real API call has written the shared system prompt to the prompt
        # cache (otherwise N workers would each pay the cache write); cache hits stay serial too
        while rest and self.meter.calls == 0 and not self._abort:
            r = rest.pop(0)
            out[r[self.id_field]] = self._safe(r)
        with ThreadPoolExecutor(max_workers=max(1, int(self.s.max_concurrency))) as pool:
            futs = {pool.submit(self._safe, r): r[self.id_field] for r in rest}
            for fut in as_completed(futs):
                res = out[futs[fut]] = fut.result()
                if res.cached or res.error == CHUNK_CAP:
                    continue
                new += 1
                if new % step == 0:
                    log.info("LLM extraction: %d new calls this run (%d/%d handled, %.0fs, %.4f USD so far)", new,
                             len(out), len(rows), time.time() - t0, self.meter.usd)
        if self._abort:
            log.warning("LLM extraction stopped early: %s", self._abort)
        if self.s.max_new_per_run is not None and self._started >= int(self.s.max_new_per_run):
            left = sum(1 for r in out.values() if r.error == CHUNK_CAP)
            log.info("chunk cap reached: %d families sent this run, %d left for later runs", self._started, left)
        return out
