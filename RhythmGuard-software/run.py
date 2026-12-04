"""Repository entry point; works without installing the source package."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from rhythmguard.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
