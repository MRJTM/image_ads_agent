"""Shared repository root and top-level directory paths."""

from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
assert (REPO_ROOT / "code").is_dir(), f"Invalid REPO_ROOT: {REPO_ROOT}"

TMP: Path = REPO_ROOT / "tmp"
BENCH: Path = TMP / "benchmark"
OUTPUT: Path = TMP / "output"
CACHE: Path = TMP / "cache"
MODELS: Path = TMP / "models"


def repo_path(*parts: str) -> Path:
    """Return a Path joined onto REPO_ROOT."""
    return REPO_ROOT.joinpath(*parts)
