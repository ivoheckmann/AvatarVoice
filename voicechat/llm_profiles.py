"""LLM profiles from config/llm.toml, picked by AF_LLM_PROFILE (default: local).

Standard library only: the launcher and scripts/download_models.py load it too.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "llm.toml"
FIELDS = ("base_url", "model", "api_key_env", "local")


@dataclass
class LLMProfile:
    name: str
    base_url: str
    model: str
    api_key_env: str
    local: bool
    params: dict = field(default_factory=dict)   # extra request fields

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) or None if self.api_key_env else None

    @property
    def port(self) -> int:
        """Port of a local profile's model server."""
        return urlsplit(self.base_url).port or 8000


def load_profile(name: str | None = None, path: Path = CONFIG) -> LLMProfile:
    name = name or os.environ.get("AF_LLM_PROFILE") or "local"
    with open(path, "rb") as f:
        profiles = tomllib.load(f).get("profiles", {})
    if name not in profiles:
        raise ValueError(f"unknown LLM profile {name!r} (AF_LLM_PROFILE); {path.name} has: {', '.join(profiles)}")
    p = profiles[name]
    missing = [k for k in FIELDS if k not in p]
    if missing:
        raise ValueError(f"LLM profile {name!r} in {path.name} lacks: {', '.join(missing)}")
    return LLMProfile(name, p["base_url"].rstrip("/"), p["model"], p["api_key_env"], p["local"],
                      dict(p.get("params", {})))


def load_env_file(path: Path = ROOT / ".env") -> None:
    """Set KEY=VALUE lines from `path`; variables that are already set win."""
    try:
        lines = path.read_text().splitlines()
    except FileNotFoundError:
        return
    for line in lines:
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
