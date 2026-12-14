"""Paired M4 experiments and CPU/rANS measurements across both hyperprior methods."""

from pathlib import Path

from balle2018.runtime import ROOT

FINAL = ROOT / "variable_rate/runs/final"


def run_dir(name, training=FINAL):
    """Locate a fixed or conditional run; synthetic queues have a single temporary root."""
    if training == FINAL and name.startswith("baseline-lambda"):
        return ROOT / "balle2018/runs/final" / name
    return training / name


def crop_path(value):
    """Original crop receipts used data/; fresh ones include the method directory."""
    path = Path(value)
    if path.parts[:1] == ("data",):
        path = "balle2018" / path
    return (ROOT / path).resolve()
