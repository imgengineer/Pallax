"""Allow ``python -m pallax.cli`` execution."""

from . import main

if __name__ == "__main__":
    raise SystemExit(main())
