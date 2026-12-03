"""Module entrypoint for `python -m experiments.dpgnn_model`."""

import sys

from experiments.dpgnn_model.cli import main

if __name__ == "__main__":
    sys.exit(main())
