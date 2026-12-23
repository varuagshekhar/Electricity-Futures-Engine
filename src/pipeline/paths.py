"""Single place for folder locations. Data lives outside the git repo."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO.parent / "data"
RAW = DATA / "Raw"
CLEAN = DATA / "clean"
REPORTS = REPO / "reports"
