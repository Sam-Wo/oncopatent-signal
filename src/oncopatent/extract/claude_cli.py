"""Claude Code CLI backend: run LLM extraction on a Claude subscription instead of API credits.

``ClaudeCodeClient`` is a drop-in for the part of ``anthropic.Anthropic`` that
``LLMExtractor`` uses (``client.messages.create(**kwargs)``). Each call runs

    claude -p --model <model> --output-format json --json-schema <schema>
           --system-prompt <system> --tools "" --no-session-persistence [--effort <e>]

with the user message on stdin, and wraps the CLI's JSON result as an SDK-like response.
Caching, validation retries, normalisation, pilot gating and budget guards in
``LLMExtractor`` therefore work unchanged.

Auth: the CLI's own login (``claude`` interactive login, or ``CLAUDE_CODE_OAUTH_TOKEN``
from ``claude setup-token`` on headless machines such as a homelab container).
``ANTHROPIC_API_KEY`` is removed from the subprocess environment so calls are never
silently billed to API credits.

Usage limits: subscription calls count against the plan's usage limits, not dollars.
When the CLI reports a usage limit, ``UsageLimitReached`` is raised; ``LLMExtractor``
treats it as fatal for the run, the remaining families fall back to rules, and the
on-disk cache means the next run resumes where this one stopped.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

log = logging.getLogger(__name__)

_LIMIT_RE = re.compile(r"usage limit|hit your limit|limit reached|rate.?limit|too many requests|quota", re.IGNORECASE)
_REFUSAL_RE = re.compile(r"can'?t help with this|anthropic\.com/legal/aup", re.IGNORECASE)
_AUTH_RE = re.compile(r"not logged in|invalid api key|authenticat|login|unauthori[sz]ed|oauth", re.IGNORECASE)


class ClaudeCLIError(RuntimeError):
    """One call failed (bad exit, unparsable output). Per-family failure; the run continues."""


class UsageLimitReached(RuntimeError):
    """Subscription usage limit hit. Fatal for the run (LLMExtractor aborts; rerun later to resume)."""


class ClaudeCLIUnavailable(RuntimeError):
    """CLI missing or not authenticated. Fatal for the run."""


def find_cli(binary: str = "claude") -> str | None:
    return shutil.which(binary)


def _system_text(system) -> str:
    if isinstance(system, str):
        return system
    return "\n\n".join(b.get("text", "") for b in (system or []) if isinstance(b, dict))


def _user_text(messages) -> str:
    m = (messages or [])[-1] if messages else {}
    c = m.get("content", "")
    if isinstance(c, str):
        return c
    return "\n".join(b.get("text", "") for b in c if isinstance(b, dict))


class _Messages:
    def __init__(self, outer: ClaudeCodeClient):
        self._o = outer

    def create(self, **kwargs):
        return self._o._create(**kwargs)


class ClaudeCodeClient:
    def __init__(self, binary: str = "claude", timeout_s: float = 180.0, effort: str | None = None,
                 runner=None, extra_args: list[str] | None = None):
        self.binary = find_cli(binary) or binary
        self.timeout_s = float(timeout_s)
        self.effort = effort
        self.extra_args = list(extra_args or [])
        self._run = runner or subprocess.run  # injectable for tests
        self._cwd = tempfile.mkdtemp(prefix="oncopatent_claude_")  # no project CLAUDE.md / settings picked up
        self.messages = _Messages(self)

    def _system_file(self, text: str) -> str:
        path = os.path.join(self._cwd, f"system_{hashlib.sha256(text.encode()).hexdigest()[:12]}.md")
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        return path

    def _env(self) -> dict:
        env = dict(os.environ)
        for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
            env.pop(k, None)  # subscription auth only - never fall through to API billing
        return env

    def build_args(self, kwargs: dict) -> list[str]:
        # the system prompt goes through a file: on Windows `claude` is a .cmd shim and cmd.exe caps the
        # command line at 8191 characters, which a ~10k-character prompt exceeds
        args = [self.binary, "-p", "--model", str(kwargs["model"]), "--output-format", "json",
                "--tools", "", "--no-session-persistence", "--strict-mcp-config",
                "--system-prompt-file", self._system_file(_system_text(kwargs.get("system")))]
        fmt = ((kwargs.get("output_config") or {}).get("format") or {})
        if fmt.get("type") == "json_schema" and fmt.get("schema"):
            args += ["--json-schema", json.dumps(fmt["schema"])]
        effort = (kwargs.get("output_config") or {}).get("effort") or self.effort
        if effort:
            args += ["--effort", str(effort)]
        return args + self.extra_args

    def _create(self, **kwargs):
        args = self.build_args(kwargs)
        try:
            proc = self._run(args, input=_user_text(kwargs.get("messages")), capture_output=True, text=True,
                             encoding="utf-8", timeout=self.timeout_s, cwd=self._cwd, env=self._env())
        except FileNotFoundError as e:
            raise ClaudeCLIUnavailable(f"Claude Code CLI not found ({self.binary}); install it or set "
                                       f"extract.llm.provider=anthropic") from e
        except subprocess.TimeoutExpired as e:
            raise ClaudeCLIError(f"claude -p timed out after {self.timeout_s:.0f}s") from e
        stdout, stderr = proc.stdout or "", proc.stderr or ""
        try:
            d = json.loads(stdout)
        except json.JSONDecodeError:
            msg = (stderr or stdout).strip()[:300]
            self._raise_for(msg, proc.returncode)
            raise ClaudeCLIError(f"unparsable CLI output (exit {proc.returncode}): {msg}") from None
        if _REFUSAL_RE.search(str(d.get("result") or "")):
            # usage-policy classifier declined this input: a per-family outcome, answered like the API's
            # stop_reason=refusal so LLMExtractor caches it (never re-sent) and the family keeps its rules values
            log.info("CLI refusal (%s)", str(d.get("result"))[:120].replace("\n", " "))
            return SimpleNamespace(content=[], usage=SimpleNamespace(input_tokens=0, output_tokens=0,
                                   cache_read_input_tokens=0, cache_creation_input_tokens=0),
                                   stop_reason="refusal", id=d.get("session_id"), _request_id=d.get("session_id"),
                                   notional_usd=0.0)
        if d.get("is_error") or proc.returncode != 0:
            self._raise_for(str(d.get("result") or stderr)[:300], proc.returncode)
            raise ClaudeCLIError(f"CLI error ({d.get('subtype')}): {str(d.get('result'))[:300]}")
        structured = d.get("structured_output")
        text = json.dumps(structured) if structured is not None else str(d.get("result") or "")
        u = d.get("usage") or {}
        usage = SimpleNamespace(
            input_tokens=int(u.get("input_tokens") or 0),
            output_tokens=int(u.get("output_tokens") or 0),
            cache_read_input_tokens=int(u.get("cache_read_input_tokens") or 0),
            cache_creation_input_tokens=int(u.get("cache_creation_input_tokens") or 0),
        )
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], usage=usage,
                               stop_reason="end_turn", id=d.get("session_id"), _request_id=d.get("session_id"),
                               notional_usd=float(d.get("total_cost_usd") or 0.0))

    @staticmethod
    def _raise_for(msg: str, code) -> None:
        if _LIMIT_RE.search(msg or ""):
            raise UsageLimitReached(f"Claude subscription usage limit: {msg}")
        if _AUTH_RE.search(msg or ""):
            raise ClaudeCLIUnavailable(f"Claude Code CLI not authenticated: {msg} (run `claude` and log in, "
                                       f"or set CLAUDE_CODE_OAUTH_TOKEN from `claude setup-token`)")


def cli_available(binary: str = "claude") -> bool:
    return find_cli(binary) is not None
