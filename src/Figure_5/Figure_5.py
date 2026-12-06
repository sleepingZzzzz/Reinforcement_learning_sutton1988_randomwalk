"""Compute the full Figure 5 grid and save an isolated run."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Figure_5.runner import main

if __name__ == "__main__":
    main()
