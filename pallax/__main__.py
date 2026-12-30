"""Allow invoking ``python -m pallax [command] [options]`` like official ``colmap``."""

from pallax.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
