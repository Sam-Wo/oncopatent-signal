"""Command-line entry point.

    python -m oncopatent run ingest
    python -m oncopatent run all --set project.dataset=synthetic
    python -m oncopatent run labels --set labels.window_years=7
    python -m oncopatent stages

Each stage is a module exposing `run(cfg) -> dict` (a metrics summary).
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
import time

from oncopatent.config import load_config
from oncopatent.io import seed_everything, setup_logging

log = logging.getLogger("oncopatent.cli")

# Ordered pipeline. name -> "module:function"
STAGES: dict[str, str] = {
    "ingest": "oncopatent.ingest.stage:run",
    "extract": "oncopatent.extract.stage:run",
    "link": "oncopatent.link.stage:run",
    "labels": "oncopatent.labels.stage:run",
    "embed": "oncopatent.embed.stage:run",
    "gnn": "oncopatent.gnn.stage:run",
    "devmodel": "oncopatent.devmodel.stage:run",
    "landscape": "oncopatent.landscape.stage:run",
    "export": "oncopatent.export.stage:run",
    # run by name only (not part of 'all' / 'from:'): needs the link stage's CT.gov download, and its
    # output is read by the next link run (real data: link -> extract_trials (chunked) -> link)
    "extract_trials": "oncopatent.extract.trials:run",
    "ownership": "oncopatent.ingest.ownership:run",
}
ON_DEMAND = {"extract_trials", "ownership"}


def resolve(stage: str):
    mod_name, fn = STAGES[stage].split(":")
    return getattr(importlib.import_module(mod_name), fn)


def run_stage(stage: str, cfg) -> dict:
    t0 = time.time()
    log.info("=== stage %s (dataset=%s, window=%s) ===", stage, cfg.dataset, cfg["labels"]["window_years"])
    cfg.paths.ensure()
    seed_everything(cfg.seed)
    out = resolve(stage)(cfg) or {}
    log.info("=== stage %s done in %.1fs ===", stage, time.time() - t0)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="oncopatent")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one stage, a comma list, 'all', or 'from:<stage>'")
    r.add_argument("stage")
    r.add_argument("--config", default=None)
    r.add_argument("--set", action="append", default=[], metavar="key=value")
    r.add_argument("-v", "--verbose", action="store_true")
    sub.add_parser("stages", help="list stages")
    args = p.parse_args(argv)

    if args.cmd == "stages":
        print("\n".join(STAGES))
        return 0

    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    cfg = load_config(args.config, args.set)
    names = [s for s in STAGES if s not in ON_DEMAND]
    if args.stage == "all":
        todo = names
    elif args.stage.startswith("from:"):
        todo = names[names.index(args.stage[5:]):]
    else:
        todo = [s.strip() for s in args.stage.split(",")]
    unknown = [s for s in todo if s not in STAGES]
    if unknown:
        p.error(f"unknown stage(s): {unknown}; choose from {list(STAGES)}")
    summary = {}
    for s in todo:
        summary[s] = run_stage(s, cfg)
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
