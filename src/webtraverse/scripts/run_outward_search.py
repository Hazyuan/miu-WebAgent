"""
Deprecated shim for CLI. New entrypoint lives in webtraverse.cli.search.
"""

from webtraverse.cli.search import main  # noqa: F401


if __name__ == "__main__":
    main()
