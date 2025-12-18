from __future__ import annotations

"""
Centralized .env loader so all entrypoints can share the same behavior.
"""

from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


def load_env(dotenv_path: Optional[str | Path] = None, override: bool = False) -> None:
    """
    Load environment variables from a .env file if present.

    - Defaults to project root .env (two levels up from this file).
    - Does nothing if the file is missing.
    - Does not override existing environment variables unless override=True.
    """
    if dotenv_path is None:
        dotenv_path = Path(__file__).resolve().parents[2] / ".env"
    else:
        dotenv_path = Path(dotenv_path)
    load_dotenv(dotenv_path, override=override)


__all__ = ["load_env"]
