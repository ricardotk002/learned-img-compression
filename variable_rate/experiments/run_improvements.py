"""Branch the verified 25k variable model into a paired sampling × LR experiment."""

import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

from balle2018.data import CropDataset, read_manifest
from balle2018.model import build_model
from balle2018.runtime import (
    ROOT,
    choose_device,
    environment,
    load_checkpoint,
    portable_path,
    restore_rng,
    rng_state,
    save_checkpoint,
    sha256,
)
from balle2018.train import configure_optimizers, training_step, validate
from variable_rate.experiments.final_training import verify_checkpoint
from variable_rate.experiments.run_final_experiments import (
    FINAL,
    launch,
    publish,
    read,
    restore,
    running,
    worker_lock,
)

OUTPUT = ROOT / "variable_rate/runs/improvements"
START = FINAL / "variable/stage1.pt"
BRANCHES = {"anchored": (True, False), "anchored-cosine": (True, True),
            "mixed-cosine": (False, True)}


def sample(seed, step, anchored):
    # Reproduce the original quality and Δ exactly on non-anchor steps.
    rng = random.Random(f"{seed}:{step}")
    q, delta = rng.randrange(4), 2 ** rng.uniform(-1, 1)
    if anchored and random.Random(f"anchor:{seed}:{step}").random() < 0.5:
        delta = 1.0
    return q, delta


def train(name, cfg, update):
    anchored, cosine = BRANCHES[name]
    folder = Path(cfg["output"])
    folder.mkdir(exist_ok=True)
    resume, _ = restore(cfg)
    state = load_checkpoint(resume or START)
    if state["manifest_hashes"] != {k: sha256(cfg[k]) for k in ("train_manifest", "val_manifest")}:
        raise ValueError("The training split changed")
    device = choose_device(cfg["device"])
    dataset = CropDataset(cfg["train_manifest"], cfg["crop_size"])
    files = read_manifest(cfg["val_manifest"])
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(state["model"])
    opt, aux = configure_optimizers(model, cfg)
    opt.load_state_dict(state["optimizer"])
    aux.load_state_dict(state["aux_optimizer"])
    opt.param_groups[0]["lr"] = cfg["learning_rate"]
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg["steps"] - cfg["mixed_start_step"], eta_min=1e-5) if cosine else
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=cfg["lr_factor"], patience=cfg["lr_patience"]))
    if resume:
        scheduler.load_state_dict(state["scheduler"])
        opt.param_groups[0]["lr"] = scheduler.get_last_lr()[0]
    else:
        state.update(config=cfg, phase="mixed", best=math.inf, anchors=0,
                     phase_transitions=[{"step": 25001, "from": "fixed", "to": "mixed",
                                         "elapsed_seconds": state["training_elapsed_seconds"]}])
    restore_rng(state["rng"])
    publish(folder / "config.json", cfg)
    first, previous = state["step"], state["training_elapsed_seconds"]
    started = time.perf_counter()

    def save(path):
        state.update(model=model.state_dict(), optimizer=opt.state_dict(),
                     aux_optimizer=aux.state_dict(), scheduler=scheduler.state_dict(),
                     rng=rng_state(), training_elapsed_seconds=previous + time.perf_counter() - started)
        save_checkpoint(folder / path, state)

    if not resume:
        save("latest.pt")
    update(name, first)
    for step in range(first + 1, cfg["steps"] + 1):
        q, d = sample(cfg["control_seed"], step, anchored)
        batch = torch.stack([dataset[random.randrange(len(dataset))]
                             for _ in range(cfg["batch_size"])]).to(device)
        lr = opt.param_groups[0]["lr"]
        metrics = training_step(model, batch, q, d, cfg["lambdas"][q], opt, aux, cfg["clip_max_norm"])
        if cosine:
            scheduler.step()
        state["step"] = step
        state["quality_updates"][q] += 1
        state["phase_updates"]["mixed"] += 1
        state["anchors"] += int(d == 1)
        if step % cfg["log_every"] == 0 or step == first + 1:
            row = {"step": step, "phase": "mixed", "quality": q, "delta": d, "lr": lr,
                   "lambda": cfg["lambdas"][q], "anchors": state["anchors"], **metrics,
                   "seconds_per_step": (time.perf_counter() - started) / (step - first)}
            with (folder / "train.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            update(name, step)
        if step % cfg["validate_every"] == 0:
            loss, points = validate(model, files, cfg["lambdas"], cfg["validation_deltas"], device)
            if not math.isfinite(loss):
                raise FloatingPointError("Invalid validation loss")
            if not cosine:
                scheduler.step(loss)
            with (folder / "validation.jsonl").open("a") as f:
                print(json.dumps({"step": step, "phase": "mixed", "loss": loss,
                                  "operating_points": points}), file=f)
            print(f"{name} {step}: validation {loss:.5f}, lr={lr:g}", flush=True)
            if loss < state["best"]:
                state["best"] = loss
                save("best.pt")
        if step % cfg["save_every"] == 0:
            save("latest.pt")
    verify_checkpoint(cfg)


def worker():
    def update(branch, step):
        publish(OUTPUT / "status.json", {"pid": os.getpid(), "branch": branch, "step": step,
                "updated": datetime.now().astimezone().isoformat(timespec="seconds")})

    with worker_lock(OUTPUT):
        update("checking", 0)
        try:
            import subprocess
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
            parent = load_checkpoint(START)
            cfg = parent["config"]
            if (parent["step"] != 25000 or parent["phase"] != "fixed" or
                    cfg != read(FINAL / "plan.json")["jobs"]["variable"] or
                    sha256(START) != read(START.parent / "coding-verification.json")["stage1_sha256"]):
                raise ValueError("Unexpected stage-one checkpoint")
            torch.set_num_threads(cfg["num_threads"])
            plan = {"parent": portable_path(START), "parent_sha256": sha256(START),
                    "environment": environment(),
                    "source": sha256(__file__), "jobs": {
                        name: {**cfg, "output": f"variable_rate/runs/improvements/{name}",
                               "anchor_probability": 0.5 if anchor else 0,
                               "cosine_min_lr": 1e-5 if cosine else None}
                        for name, (anchor, cosine) in BRANCHES.items()}}
            if (OUTPUT / "plan.json").exists() and read(OUTPUT / "plan.json") != plan:
                raise ValueError("Improvement plan changed")
            publish(OUTPUT / "plan.json", plan)
            for name, job in plan["jobs"].items():
                receipt = OUTPUT / name / "coding-verification.json"
                if receipt.exists():
                    if sha256(receipt.parent / "best.pt") != read(receipt)["checkpoint_sha256"]:
                        raise ValueError("Selected weights changed")
                    continue
                train(name, job, update)
            update("completed", 50000)
        except BaseException:
            update("failed", 0)
            raise


if __name__ == "__main__":
    os.chdir(ROOT)
    OUTPUT.mkdir(exist_ok=True)
    if sys.argv[1:] == ["--background"]:
        launch(OUTPUT, __file__)
    elif sys.argv[1:] == ["--status"]:
        print(read(OUTPUT / "status.json"), "active:", running(OUTPUT))
    elif not sys.argv[1:]:
        worker()
    else:
        raise SystemExit("Use --background or --status")
