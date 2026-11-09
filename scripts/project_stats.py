"""Project analytics: code size, build effort (Claude Code tokens/time), data volumes, spend, pipeline timings.

    python scripts/project_stats.py                  # writes docs/PROJECT_STATS.md + docs/project_stats.json
    python scripts/project_stats.py --ssh homelab    # also reads LLM-extraction progress from the homelab

Every number is computed from what is on disk; rerun any time. Each run also appends one row to
docs/stats_history.csv so the numbers can be charted over time. Only aggregates are written: no transcript
content, prompts or secrets.

Build-effort sources: Claude Code session transcripts (~/.claude/projects/<project>/*.jsonl, subagents
included). Each API response carries its token usage; responses are de-duplicated by message id. Active time
sums the gaps between consecutive events, counting at most 10 minutes per gap (longer gaps are idle).
API-equivalent cost is not derivable from tokens without a price table, so the /cost snapshots you paste
into docs/build_sessions.csv are reported as given.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
IDLE_GAP_S = 600

LANG = {".py": "Python", ".ts": "TypeScript", ".tsx": "TypeScript", ".js": "JavaScript", ".mjs": "JavaScript",
        ".css": "CSS", ".md": "Markdown", ".yaml": "YAML", ".yml": "YAML", ".toml": "TOML", ".sh": "Shell",
        ".sql": "SQL", ".ipynb": "Notebook", ".json": "JSON", ".csv": "CSV (data)", ".jsonl": "JSONL (data)",
        ".html": "HTML"}
CODE_LANGS = {"Python", "TypeScript", "JavaScript", "CSS", "Shell", "SQL", "HTML"}


# ----------------------------------------------------------------------------- code
def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                              check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return ""


def code_stats() -> dict:
    files = [ROOT / f for f in _git("ls-files", "-co", "--exclude-standard").splitlines() if f]
    by_lang: dict[str, dict] = defaultdict(lambda: {"files": 0, "lines": 0, "nonblank": 0})
    by_area: dict[str, int] = defaultdict(int)
    for p in files:
        lang = LANG.get(p.suffix.lower())
        if lang is None or not p.is_file() or p.stat().st_size > 5_000_000:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if lang == "Notebook":
            try:
                text = "\n".join("".join(c.get("source", [])) for c in json.loads(text).get("cells", []))
            except json.JSONDecodeError:
                continue
        lines = text.splitlines()
        nb = sum(1 for ln in lines if ln.strip())
        s = by_lang[lang]
        s["files"] += 1
        s["lines"] += len(lines)
        s["nonblank"] += nb
        if lang in CODE_LANGS:
            area = p.relative_to(ROOT).parts[0]
            by_area[area] += nb
    tests = sum(len(re.findall(r"^def test_|^    def test_", (ROOT / f).read_text(encoding="utf-8"), re.M))
                for f in _git("ls-files", "-co", "--exclude-standard", "tests").splitlines() if f.endswith(".py"))
    log = _git("log", "--format=%aI").split()
    code_lines = sum(v["nonblank"] for k, v in by_lang.items() if k in CODE_LANGS)
    return {
        "code_lines_nonblank": code_lines,
        "by_language": dict(sorted(by_lang.items(), key=lambda kv: -kv[1]["nonblank"])),
        "code_lines_by_area": dict(sorted(by_area.items(), key=lambda kv: -kv[1])),
        "n_tests": tests,
        "git": {"commits": len(log), "first": log[-1] if log else None, "last": log[0] if log else None},
    }


# ----------------------------------------------------------------------------- build effort (Claude Code)
def transcripts_dir() -> Path:
    return Path.home() / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(ROOT))


def _ts(s: str | None) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None
    except ValueError:
        return None


def build_stats(tdir: Path) -> dict:
    files = sorted(tdir.rglob("*.jsonl")) if tdir.exists() else []
    msgs: dict[str, dict] = {}
    times: list[dt.datetime] = []
    prompts = 0
    sessions = set()
    for f in files:
        sub = "subagents" in f.parts
        for line in f.open(encoding="utf-8", errors="replace"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = _ts(d.get("timestamp"))
            if t:
                times.append(t)
            if d.get("sessionId") and not sub:
                sessions.add(d["sessionId"])
            m = d.get("message") or {}
            if d.get("type") == "user" and (d.get("origin") or {}).get("kind") == "human" and not sub:
                prompts += 1
            if d.get("type") == "assistant" and m.get("usage") and m.get("id"):
                msgs[m["id"]] = {"model": m.get("model") or "?", "usage": m["usage"], "sub": sub}
    per_model: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    sub_out = all_out = 0
    for m in msgs.values():
        u, pm = m["usage"], per_model[m["model"]]
        pm["requests"] += 1
        for k, out in (("input_tokens", "input"), ("output_tokens", "output"),
                       ("cache_read_input_tokens", "cache_read"), ("cache_creation_input_tokens", "cache_write")):
            pm[out] += int(u.get(k) or 0)
        all_out += int(u.get("output_tokens") or 0)
        sub_out += int(u.get("output_tokens") or 0) if m["sub"] else 0
    times.sort()
    active = sum(min((b - a).total_seconds(), IDLE_GAP_S) for a, b in zip(times, times[1:]))
    tot = {k: sum(v[k] for v in per_model.values()) for k in ("requests", "input", "output", "cache_read", "cache_write")}
    return {
        "transcript_files": len(files), "sessions": len(sessions), "human_prompts": prompts,
        "api_requests": tot["requests"], "tokens": tot,
        "tokens_total_processed": tot["input"] + tot["output"] + tot["cache_read"] + tot["cache_write"],
        "by_model": {k: dict(v) for k, v in per_model.items()},
        "subagent_share_of_output": round(sub_out / all_out, 3) if all_out else None,
        "first_event": times[0].isoformat() if times else None, "last_event": times[-1].isoformat() if times else None,
        "wall_hours": round((times[-1] - times[0]).total_seconds() / 3600, 2) if times else 0,
        "active_hours": round(active / 3600, 2),
        "cost_snapshots": _read_csv(DOCS / "build_sessions.csv"),
    }


# ----------------------------------------------------------------------------- data, spend, pipeline
def _read_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def _rows(p: Path) -> int | None:
    if not p.exists():
        return None
    import pyarrow.parquet as pq

    return pq.ParquetFile(p).metadata.num_rows


def data_stats() -> dict:
    out = {}
    for ds in ("real", "synthetic"):
        d = ROOT / "data" / ds
        if not d.exists():
            continue
        proc = d / "processed"
        cache = d / "cache" / "extraction"
        out[ds] = {
            "raw_publications": _rows(d / "raw" / "publications_nested.parquet"),
            "publications": _rows(proc / "publications.parquet"),
            "families": _rows(proc / "families.parquet"),
            "family_citation_edges": _rows(proc / "family_citations.parquet"),
            "extractions": _rows(proc / "extractions.parquet"),
            "trials": _rows(proc / "trials.parquet"),
            "patent_trial_links": _rows(proc / "links.parquet"),
            "llm_cached_families": sum(1 for _ in cache.glob("*.json")) if cache.exists() else 0,
            "bytes": {sub.name: _dir_bytes(sub) for sub in sorted(d.iterdir()) if sub.is_dir()},
        }
        meta = ROOT / "artifacts" / ds / "ingest" / "stats.json"
        if meta.exists():
            s = json.loads(meta.read_text(encoding="utf-8"))
            out[ds]["ingest"] = {k: s.get(k) for k in ("n_candidate_families", "pubs_per_family_mean",
                                                        "jurisdictions_mean", "families_with_claims",
                                                        "priority_year_range")}
    return out


def spend_stats() -> dict:
    rows = _read_csv(DOCS / "spend_log.csv")
    usd = sum(float(r.get("usd") or 0) for r in rows)
    gb = sum(float(r.get("billed_gb") or 0) for r in rows if r.get("category") == "bigquery")
    notional = sum(float(m) for r in rows for m in re.findall(r"API-equivalent ([0-9.]+) USD", r.get("item", "")))
    calls = sum(int(m) for r in rows for m in re.findall(r": (\d+) calls", r.get("item", "")))
    return {"usd_billed": round(usd, 2), "bigquery_gb_scanned": round(gb, 1), "llm_calls_logged": calls,
            "llm_api_equivalent_usd": round(notional, 4), "entries": len(rows)}


def pipeline_timings() -> dict:
    out: dict[str, dict] = {}
    for f in sorted((ROOT / "logs").glob("*.log")):
        for line in f.open(encoding="utf-8", errors="replace"):
            m = re.search(r"=== stage (\w+) done in ([0-9.]+)s", line)
            if m:
                out.setdefault(f.stem, {})[m.group(1)] = round(float(m.group(2)) / 60, 1)
    return {"minutes_by_log": out}


def homelab_stats(host: str) -> dict:
    cmd = ("cd ~/oncopatent-signal && echo cached=$(ls data/real/cache/extraction 2>/dev/null | wc -l) && "
           "echo chunks_ok=$(grep -c 'chunk ok' logs/extract_cron.log 2>/dev/null || echo 0) && "
           "echo last=$(tail -1 logs/extract_cron.log 2>/dev/null)")
    try:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, cmd],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"error": str(e)}
    kv = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    return {"host": host, "llm_cached_families": int(kv.get("cached", "0") or 0),
            "chunks_ok": int(kv.get("chunks_ok", "0") or 0), "last_cron_line": kv.get("last", "")}


# ----------------------------------------------------------------------------- render
def _n(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:,.2f}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def _gb(b: int) -> str:
    return f"{b / 1e9:.2f} GB" if b >= 1e8 else f"{b / 1e6:.1f} MB"


def render(s: dict) -> str:
    c, b, sp = s["code"], s["build"], s["spend"]
    L = [f"# Project stats\n\n_Generated {s['generated']} by `scripts/project_stats.py`. Rerun to refresh._\n",
         "## At a glance\n", "| | |", "|---|---|",
         f"| Code (non-blank lines) | {_n(c['code_lines_nonblank'])} |",
         f"| Tests | {_n(c['n_tests'])} |",
         f"| Git commits | {_n(c['git']['commits'])} |"]
    real = s["data"].get("real", {})
    if real:
        L += [f"| Real patent publications | {_n(real.get('publications'))} |",
              f"| Real oncology patent families | {_n(real.get('families'))} |",
              f"| Family citation edges | {_n(real.get('family_citation_edges'))} |"]
    llm_done = (s.get("homelab") or {}).get("llm_cached_families") or real.get("llm_cached_families")
    if real.get("families"):
        L.append(f"| Families with LLM extraction | {_n(llm_done)} ({(llm_done or 0) / real['families']:.1%}) |")
    L += [f"| Claude Code build time (active / wall) | {b['active_hours']} h / {b['wall_hours']} h |",
          f"| Claude Code tokens processed | {_n(b['tokens_total_processed'])} |",
          f"| BigQuery scanned | {sp['bigquery_gb_scanned']} GB |",
          f"| Money billed | ${sp['usd_billed']:.2f} |", ""]

    L += ["## Code\n", "| Language | Files | Lines | Non-blank |", "|---|---:|---:|---:|"]
    L += [f"| {k} | {v['files']} | {v['lines']:,} | {v['nonblank']:,} |" for k, v in c["by_language"].items()]
    L += ["", "Code lines (non-blank) by top-level folder: "
          + ", ".join(f"`{k}` {v:,}" for k, v in c["code_lines_by_area"].items()), ""]

    L += ["## Build effort (Claude Code)\n",
          f"{b['sessions']} session(s), {b['human_prompts']} human prompts, {_n(b['api_requests'])} model requests "
          f"from {b['transcript_files']} transcript files. Subagents produced "
          f"{(b['subagent_share_of_output'] or 0):.0%} of output tokens.\n",
          "| Model | Requests | Input | Output | Cache read | Cache write |", "|---|---:|---:|---:|---:|---:|"]
    L += [f"| {m} | {v['requests']:,} | {v['input']:,} | {v['output']:,} | {v['cache_read']:,} | {v['cache_write']:,} |"
          for m, v in sorted(b["by_model"].items())]
    if b["cost_snapshots"]:
        L += ["", "`/cost` snapshots (pasted from Claude Code, API-equivalent; covered by the subscription):", "",
              "| Date | Session | API-equivalent USD | Note |", "|---|---|---:|---|"]
        L += [f"| {r.get('date')} | {r.get('session')} | {r.get('api_equivalent_usd')} | {r.get('note')} |"
              for r in b["cost_snapshots"]]
    L.append("")

    L += ["## Data\n", "| | " + " | ".join(s["data"]) + " |", "|---|" + "---:|" * len(s["data"])]
    for k in ("raw_publications", "publications", "families", "family_citation_edges", "extractions", "trials",
              "patent_trial_links", "llm_cached_families"):
        L.append(f"| {k.replace('_', ' ')} | " + " | ".join(_n(v.get(k)) for v in s["data"].values()) + " |")
    for ds, v in s["data"].items():
        L.append(f"\nDisk ({ds}): " + ", ".join(f"`{k}` {_gb(x)}" for k, x in v["bytes"].items() if x))
    L.append("")

    L += ["## Spend\n", f"- Billed: **${sp['usd_billed']:.2f}** ({sp['entries']} spend-log entries)",
          f"- BigQuery scanned: {sp['bigquery_gb_scanned']} GB (sandbox free tier: 1 TB/month)",
          f"- LLM extraction calls logged: {sp['llm_calls_logged']:,}, API-equivalent "
          f"${sp['llm_api_equivalent_usd']:.2f} (run on the Claude subscription)", ""]
    if s["pipeline"]["minutes_by_log"]:
        L += ["## Pipeline timings (minutes)\n"]
        for log, st in s["pipeline"]["minutes_by_log"].items():
            L.append(f"- `{log}`: " + ", ".join(f"{k} {v}" for k, v in st.items()))
        L.append("")
    if s.get("homelab"):
        h = s["homelab"]
        L += ["## Homelab extraction\n", f"- LLM-extracted families cached: {_n(h.get('llm_cached_families'))}",
              f"- Successful chunks: {_n(h.get('chunks_ok'))}", f"- Last cron line: `{h.get('last_cron_line')}`", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssh", help="homelab ssh host to read extraction progress from")
    ap.add_argument("--transcripts", type=Path, default=None)
    a = ap.parse_args(argv)
    s = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "code": code_stats(),
         "build": build_stats(a.transcripts or transcripts_dir()), "data": data_stats(), "spend": spend_stats(),
         "pipeline": pipeline_timings()}
    if a.ssh:
        s["homelab"] = homelab_stats(a.ssh)
    DOCS.mkdir(exist_ok=True)
    (DOCS / "project_stats.json").write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
    (DOCS / "PROJECT_STATS.md").write_text(render(s), encoding="utf-8")
    hist = DOCS / "stats_history.csv"
    new = not hist.exists()
    real = s["data"].get("real", {})
    with open(hist, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["generated", "code_lines", "tests", "commits", "build_active_h", "build_tokens",
                        "real_families", "llm_families", "usd_billed"])
        w.writerow([s["generated"], s["code"]["code_lines_nonblank"], s["code"]["n_tests"], s["code"]["git"]["commits"],
                    s["build"]["active_hours"], s["build"]["tokens_total_processed"], real.get("families"),
                    (s.get("homelab") or {}).get("llm_cached_families") or real.get("llm_cached_families"),
                    s["spend"]["usd_billed"]])
    print(f"wrote {DOCS / 'PROJECT_STATS.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
