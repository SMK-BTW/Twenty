"""Regenerate the main results: python make_results.py

Runs Machine_Learning_Project.ipynb top to bottom, which rewrites everything in results/.
"""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parent
log = root / "results" / "experiment_log.csv"
log.unlink(missing_ok=True)  # the notebook appends to this log, so start it fresh

nb = nbformat.read(root / "Machine_Learning_Project.ipynb", as_version=4)
NotebookClient(nb, timeout=-1, resources={"metadata": {"path": str(root)}}).execute()

print((root / "results" / "main_table.csv").read_text())
