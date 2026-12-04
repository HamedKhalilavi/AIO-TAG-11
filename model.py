"""Command-line entry point for the integrated crop classifier."""

import sys

from main import main


if __name__ == "__main__":
    sys.exit(main(["--stage", "crop", *sys.argv[1:]]))
