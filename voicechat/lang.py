"""Language and persona from the environment: AF_LANG (de | en, default en) and
AF_PERSONA_FILE (default config/persona.md).

Standard library only: scripts/download_models.py loads it too.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANGS = ("de", "en")


def get_lang() -> str:
    lang = os.environ.get("AF_LANG") or "en"
    if lang not in LANGS:
        raise SystemExit(f"AF_LANG={lang!r} is not supported ({', '.join(LANGS)})")
    return lang


def load_persona() -> str | None:
    """The system prompt from the persona file. None: keep the original English
    prompt (AF_LANG=en and no AF_PERSONA_FILE set)."""
    name = os.environ.get("AF_PERSONA_FILE")
    if not name and get_lang() == "en":
        return None
    path = ROOT / (name or "config/persona.md")     # an absolute AF_PERSONA_FILE stays as it is
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as e:
        raise SystemExit(f"persona file {path} (AF_PERSONA_FILE) is not readable: {e.strerror}")
    if not text:
        raise SystemExit(f"persona file {path} (AF_PERSONA_FILE) is empty")
    return text
