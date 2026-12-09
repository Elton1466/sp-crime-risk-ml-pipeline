"""Convenience wrapper delegating data preprocessing to ``modules.cli``."""

from __future__ import annotations

import sys

from modules.cli import main as cli_main


def main() -> int:
    return cli_main(["preprocess", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
