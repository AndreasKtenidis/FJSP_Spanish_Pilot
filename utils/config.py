# utils/config.py
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict
import os

import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    if yaml is None:
        raise ImportError("PyYAML is required. Install with: pip install pyyaml")
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def deep_update(base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base

def load_config(yaml_path: str | Path, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    cfg = load_yaml(yaml_path)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg

def cfg_get(cfg: Dict[str, Any], key: str, default=None):
    cur = cfg
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur
