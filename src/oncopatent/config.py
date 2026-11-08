"""Config loading: config.yaml + env overrides + CLI --set overrides.

The config is kept as a nested dict wrapped in `Config`, which offers attribute
access (`cfg.labels.window_years`) and dotted lookup (`cfg.get("labels.window_years")`).
A plain dict keeps the YAML the single source of truth: stages read the keys
they need instead of every key being mirrored in a Python schema.
"""

from __future__ import annotations

import copy
import datetime as dt
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from oncopatent.paths import Paths

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"
ENV_PREFIX = "ONCO__"


class Section(dict):
    """dict with attribute access, recursively."""

    def __getattr__(self, key: str) -> Any:
        try:
            v = self[key]
        except KeyError as e:  # pragma: no cover - message clarity
            raise AttributeError(f"config has no key '{key}'") from e
        return Section(v) if isinstance(v, dict) and not isinstance(v, Section) else v

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _coerce(value: str) -> Any:
    """Parse a CLI/env string with YAML rules (numbers, bools, lists, null)."""
    return yaml.safe_load(value)


def _set_dotted(d: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def _get_dotted(d: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


class Config(Section):
    def get(self, dotted: str, default: Any = None) -> Any:  # type: ignore[override]
        return _get_dotted(self, dotted, default)

    # ---- convenience paths -------------------------------------------------
    @property
    def dataset(self) -> str:
        return self["project"]["dataset"]

    @property
    def is_synthetic(self) -> bool:
        """True for every dataset except "real" (synthetic, fixture, dev_* sandboxes)."""
        return self.dataset != "real"

    @property
    def seed(self) -> int:
        return int(self["project"]["seed"])

    @property
    def as_of(self) -> dt.date:
        return dt.date.fromisoformat(str(self["project"]["as_of_date"]))

    @property
    def paths(self) -> Paths:  # type: ignore[override]
        from oncopatent.paths import Paths

        return Paths(self)


def load_config(
    path: str | Path | None = None,
    overrides: list[str] | dict[str, Any] | None = None,
    use_env: bool = True,
) -> Config:
    if isinstance(path, (list, dict)):  # load_config(["a.b=1"]) convenience
        path, overrides = None, path
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = copy.deepcopy(raw)
    if use_env:
        for k, v in os.environ.items():
            if k.startswith(ENV_PREFIX):
                dotted = k[len(ENV_PREFIX):].lower().replace("__", ".")
                _set_dotted(cfg, dotted, _coerce(v))
    if isinstance(overrides, dict):
        for k, v in overrides.items():
            _set_dotted(cfg, k, v)
    elif overrides:
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"--set expects key=value, got {item!r}")
            k, v = item.split("=", 1)
            _set_dotted(cfg, k.strip(), _coerce(v.strip()))
    return Config(cfg)
