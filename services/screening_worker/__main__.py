"""Run with: python -m services.screening_worker [--once | --drain | --preflight-only]"""

import sys

from services.screening_worker.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
