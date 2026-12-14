import json
from pathlib import Path

import pytest
import torch

from balle2018.runtime import load_checkpoint, sha256
from balle2018.train import run
from variable_rate.experiments import run_improvements as branches
from variable_rate.experiments.final_training import smoke_jobs
from variable_rate.experiments.run_final_experiments import read


def test_intervention_only_replaces_delta_on_anchor_steps():
    mixed = [branches.sample(42, i, False) for i in range(25001, 26001)]
    anchored = [branches.sample(42, i, True) for i in range(25001, 26001)]
    assert [q for q, _ in anchored] == [q for q, _ in mixed]
    assert all(d == 1 or d == ref for (_, d), (_, ref) in zip(anchored, mixed))
    assert 450 < sum(d == 1 for _, d in anchored) < 550


def test_cosine_branch_recovers_exactly_and_keeps_the_shared_parent(tmp_path, monkeypatch):
    cfg = smoke_jobs(tmp_path)["variable"]
    cfg.update(device="cpu", num_threads=2, steps=8)
    run(cfg)
    source = Path(cfg["output"]) / "stage1.pt"
    original = sha256(source)
    monkeypatch.setattr(branches, "START", source)
    branch = "anchored-cosine"
    destination = tmp_path / "resumed"
    cfg.update(anchor_probability=.5, cosine_min_lr=1e-5, output=str(destination))

    def stop_at_six(_, step):
        if step == 6:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        branches.train(branch, cfg, stop_at_six)
    branches.train(branch, cfg, lambda *_: None)
    other = tmp_path / "uninterrupted"
    branches.train(branch, {**cfg, "output": str(other)}, lambda *_: None)
    assert sha256(source) == original
    end = load_checkpoint(destination / "latest.pt")
    reference = load_checkpoint(other / "latest.pt")
    assert end["scheduler"]["_last_lr"] == pytest.approx([1e-5])
    for key, value in end["model"].items():
        torch.testing.assert_close(value, reference["model"][key], rtol=0, atol=0)
    records = [json.loads(line) for line in (destination / "train.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == list(range(3, 9))
    assert read(destination / "coding-verification.json")["files"] == 20
