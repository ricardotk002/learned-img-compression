import json
from pathlib import Path

import pytest
import torch

from balle2018.model import build_model
from balle2018.runtime import load_checkpoint
from balle2018.train import run
from variable_rate.experiments.final_training import experiments, smoke_jobs
from variable_rate.experiments.run_final_experiments import execute, restore, running, worker_lock


def test_final_ablations_have_the_expected_controls():
    jobs = experiments()
    assert len({cfg["output"] for cfg in jobs.values()}) == 7
    for name in ("variable", "conditioning-only", "quantization-only", "baseline-lambda0.0067"):
        cfg = jobs[name]
        model = build_model(cfg["model"])
        assert bool(model.conditions) == (name in ("variable", "conditioning-only"))
        if name in ("variable", "quantization-only"):
            assert cfg["mixed_start_step"] < cfg["steps"]
        else:
            assert cfg["delta_range"] == [1, 1]


def test_queue_pause_resume_and_skip_verified(tmp_path):
    cfg = smoke_jobs(tmp_path)["variable"]
    cfg.update(device="cpu", num_threads=2)
    output = Path(cfg["output"])
    reference = run({**cfg, "output": str(tmp_path / "uninterrupted")})
    state = {"jobs": {"variable": {}}}
    stop = tmp_path / "stop.request"

    def pause_at_one(stage):
        if state["jobs"]["variable"].get("step") == 1:
            stop.touch()

    # Request the pause before the first scheduled validation; smoke runs log every step.
    run(cfg, should_stop=lambda: True, save_initial=True)
    assert not (output / "validation.jsonl").exists()
    assert restore(cfg)[1] == 1
    with (output / "train.jsonl").open("a") as log:
        log.write('{"step": 2}\n{"step":')
    assert execute(tmp_path, {"variable": cfg}, state, pause_at_one) == "paused"
    assert stop.exists()
    stop.unlink()
    assert execute(tmp_path, {"variable": cfg}, state, lambda _: None) == "completed"
    rows = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2, 3, 4]
    final = load_checkpoint(output / "latest.pt")
    for key, value in load_checkpoint(reference)["model"].items():
        torch.testing.assert_close(value, final["model"][key], rtol=0, atol=0)
    assert final["phase_updates"] == {"fixed": 2, "mixed": 2}
    receipt = output / "coding-verification.json"
    assert json.loads(receipt.read_text())["files"] == 20
    assert execute(tmp_path, {"variable": cfg}, state, pytest.fail) == "completed"
    with pytest.raises(ValueError, match="Unexpected checkpoint"):
        restore({**cfg, "seed": 5})


def test_only_one_worker_can_write(tmp_path):
    with worker_lock(tmp_path):
        assert running(tmp_path)
        with pytest.raises(SystemExit, match="already running"), worker_lock(tmp_path):
            pytest.fail("acquired duplicate lock")
    assert not running(tmp_path)
