from __future__ import annotations

"""
Deprecated CLI shim: forward to legacy.search main.
Use `webtraverse-iter --config ...` instead.
"""

import logging

logger = logging.getLogger(__name__)


def main() -> None:
    logger.warning("webtraverse.cli.search is deprecated; use `webtraverse-iter --config ...`.")
    try:
        from webtraverse.legacy.cli.search import main as legacy_main
    except Exception as exc:  # pragma: no cover - defensive
        raise RuntimeError("Legacy search entry is unavailable.") from exc
    legacy_main()


if __name__ == "__main__":
    main()
