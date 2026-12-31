"""Reusable, UI-independent teaching ML workflow."""
from pathlib import Path


def file_versions():
    return {path.name: path.stat().st_mtime_ns for path in Path(__file__).parent.glob("*.py")}


# app.py compares this with the files on disk and loads the package again after an update.
LOADED = file_versions()
