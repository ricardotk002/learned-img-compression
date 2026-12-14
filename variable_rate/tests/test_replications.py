import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from balle2018.runtime import load_checkpoint, sha256
from variable_rate.experiments import run_replications as rep
from variable_rate.experiments.analyze_replications import common_gap, summarize_seeds
from variable_rate.experiments.evaluate_replications import check_sweep
from variable_rate.experiments.final_training import smoke_jobs


def test_replication_forks_and_fixed_control_recovery(tmp_path):
    cfg = smoke_jobs(tmp_path)["variable"]
    cfg.update(device="cpu", num_threads=2, steps=10, mixed_start_step=5, validate_every=1)
    base = tmp_path / "s123-variable"
    endpoint = tmp_path / "s123-anchored-cosine/latest.pt"
    jobs = rep.experiments(cfg, tmp_path, base / "stage1.pt", endpoint)
    torch.set_num_threads(2)

    def train(job, stop=lambda: False):
        return rep.train_job(job, lambda row: None, stop)

    original = train(jobs[base.name])
    for name in ("s123-mixed-cosine", "s123-anchored-cosine"):
        assert train(jobs[name])["parent_sha256"] == original["stage1_sha256"]
    for name in (rep.CONTROL, rep.EXTENDED, rep.CURRICULUM):
        jobs[name].update(seed=123, control_seed=123)
    control = jobs[rep.CONTROL]
    assert train(control, lambda: True) is None
    assert train(control)["files"] == 20
    train({**control, "output": str(tmp_path / "uninterrupted")})
    resumed = load_checkpoint(Path(control["output"]) / "latest.pt")
    expected = load_checkpoint(tmp_path / "uninterrupted/latest.pt")
    assert resumed["phase_updates"] == {"fixed": 10, "mixed": 0}
    for key, value in resumed["model"].items():
        torch.testing.assert_close(value, expected["model"][key], rtol=0, atol=0)
    assert len(json.loads((Path(control["output"]) / "validation.jsonl").read_text()
                          .splitlines()[0])["operating_points"]) == 12
    assert sha256(base / "stage1.pt") == original["stage1_sha256"]
    digest = sha256(endpoint)
    assert train(jobs[rep.EXTENDED])["parent_sha256"] == digest == sha256(endpoint)
    end = load_checkpoint(tmp_path / rep.EXTENDED / "latest.pt")
    assert end["phase_updates"] == {"fixed": 5, "mixed": 10}
    assert end["scheduler"]["base_lrs"] == [1e-5]
    assert end["scheduler"]["_last_lr"] == pytest.approx([1e-6])
    for i in range(1, 6):
        q, d = rep.controls(jobs[rep.CURRICULUM], i + 5)
        level, mixed = rep.controls(jobs["s123-mixed-cosine"], i + 5)
        assert q == level and d == pytest.approx(mixed ** (i / 5))


def test_fixed_comparison_uses_one_intersection_and_seed_summary_requires_pairs():
    curves = {}
    for name, offset, factor in (("fixed-family", 0, 1), ("s42-variable", 1, 1.15),
                                 ("s42-anchored-cosine", 0, 1.02), ("s42-mixed-cosine", -1, .99)):
        curves[name] = pd.DataFrame([
            dict(quality=q, delta=1, file_bpp=factor * 2 ** (q + offset), psnr=28 + q + offset)
            for q in range(4)])
    gaps = common_gap(curves)
    assert all((g["quality_min"], g["quality_max"]) == (29, 30) for g in gaps)
    assert {g["test"]: g["bd_rate_percent"] for g in gaps} == pytest.approx({
        "s42-variable": 15, "s42-anchored-cosine": 2, "s42-mixed-cosine": -1})
    rows = pd.DataFrame([dict(dataset="test", experiment="replication", seed=seed, test="cosine",
                              anchor="base", bd_rate_percent=effect)
                         for seed, effect in zip(rep.SEEDS, [-3, 1, -1])])
    assert summarize_seeds(rows.iloc[:2]).empty
    summary = summarize_seeds(rows).iloc[0]
    assert (summary.mean_bd_rate_percent, summary.sample_sd, summary.seeds_saving_bits) == (-1, 2, 2)


def test_equal_sweeps_reject_duplicated_or_stale_rows():
    frame = pd.DataFrame([dict(image="one", run="codec", checkpoint_sha256="hash", quality=q,
                               delta=d, psnr=31., ms_ssim=.95, file_bpp=.25, file_bytes=1024)
                          for q in range(4) for d in (.5, .75, 1., 1.5, 2.)])
    check_sweep(frame, ["one"], "codec", "hash")
    with pytest.raises(ValueError):
        check_sweep(frame, ["one"], "codec", "changed")
    frame.iloc[0] = frame.iloc[1]
    with pytest.raises(ValueError):
        check_sweep(frame, ["one"], "codec", "hash")
