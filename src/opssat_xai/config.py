"""Reads the settings from the YAML files. Every script starts with this.

A config can include other files, and --set changes a single value from the command line.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import yaml

from opssat_xai.io import relative_to_root, resolve

DEFAULT_CONFIG = "configs/base.yaml"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge two configs. Values from override win."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a config file together with the files it includes."""
    p = resolve(path)
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    includes = raw.pop("include", []) or []
    merged: dict[str, Any] = {}
    for inc in includes:
        inc_path = Path(inc)
        if not inc_path.is_absolute():
            inc_path = p.parent / inc_path
        merged = deep_merge(merged, load_config(inc_path))
    merged = deep_merge(merged, raw)
    merged["_config_files"] = list(merged.get("_config_files", [])) + [relative_to_root(p)]
    return merged


def set_by_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    """Set one nested value, for example "a.b.c"."""
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
        if not isinstance(node, dict):
            raise KeyError(f"Cannot descend into non-dict key '{k}' of override '{dotted}'")
    node[keys[-1]] = value


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply the values given with --set."""
    out = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must look like key.path=value")
        key, _, raw = item.partition("=")
        set_by_path(out, key.strip(), yaml.safe_load(raw))
    return out


def build_parser(description: str) -> argparse.ArgumentParser:
    """Command line options that all scripts share."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", action="append", default=None,
                        help=f"YAML config file(s), merged in order (default: {DEFAULT_CONFIG})")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set stability.n_copies=15")
    parser.add_argument("--force", action="store_true", help="overwrite an existing run directory")
    parser.add_argument("--resume", action="store_true", help="continue a run from its checkpoints")
    return parser


def config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Build the final config from the command line options."""
    paths = args.config or [DEFAULT_CONFIG]
    cfg: dict[str, Any] = {}
    for p in paths:
        cfg = deep_merge(cfg, load_config(p))
    return apply_overrides(cfg, args.overrides)


def active_feature_names(cfg: dict[str, Any]) -> list[str]:
    """Features in use, without the excluded ones."""
    names = list(cfg["features"]["names"])
    exclude = set(cfg["features"].get("exclude") or [])
    unknown = exclude - set(names)
    if unknown:
        raise ValueError(f"features.exclude contains unknown feature names: {sorted(unknown)}")
    return [n for n in names if n not in exclude]


def results_dir(cfg: dict[str, Any], *parts: str) -> Path:
    """Folder for the results of this run."""
    return resolve(Path(cfg["paths"]["results"]) / cfg["run_name"] / Path(*parts))


def figures_dir(cfg: dict[str, Any], *parts: str) -> Path:
    """Folder for the figures of this run."""
    return resolve(Path(cfg["paths"]["figures"]) / cfg["run_name"] / Path(*parts))


def processed_dir(cfg: dict[str, Any]) -> Path:
    """Folder for the scaler and other prepared data of this run."""
    return resolve(Path(cfg["paths"]["data_processed"]) / cfg["run_name"])
