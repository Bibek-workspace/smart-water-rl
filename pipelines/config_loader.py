"""
pipelines/config_loader.py

Loads YAML config files and exposes them as plain Python dicts.
Also supports config merging (base config + override dict).
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional


def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML config file and return as a dict."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def merge_configs(base: Dict[str, Any], override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Deep-merge override dict into base dict.
    Override values take precedence.
    """
    if not override:
        return base
    merged = base.copy()
    for k, v in override.items():
        if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
            merged[k] = merge_configs(merged[k], v)
        else:
            merged[k] = v
    return merged


def get_env_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the 'env' subsection from a full config dict."""
    return cfg.get("env", {})


def get_training_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the 'training' subsection."""
    return cfg.get("training", {})
