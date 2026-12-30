"""Allow running via `python -m docket`."""

import sys

from docket.cli import main

if __name__ == "__main__":
    sys.exit(main())
