"""Allow ``python -m prime_obs`` to behave like the installed console script."""

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
