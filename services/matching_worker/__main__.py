"""Run with: python -m services.matching_worker [--once | --drain]"""

import sys

from services.matching_worker.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
