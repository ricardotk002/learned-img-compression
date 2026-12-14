"""Time-bounded paired M4 experiments. One training writer, one independent CPU reader."""

import argparse
import json
import math
import os
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

from balle2018.runtime import ROOT
from variable_rate.experiments.run_final_experiments import (
    FINAL,
    launch,
    publish,
    read,
    restore,
    running,
    worker_lock,
)

TRAIN = ROOT / "variable_rate/runs/replications"
RESULTS = ROOT / "variable_rate/results/replications"
SEEDS = (42, 123, 456)
METHODS = ("variable", "mixed-cosine", "anchored-cosine")
CONTROL = "s42-fixed-cosine"
EXTENDED = "s42-extended"
CURRICULUM = "s42-curriculum"
OPTIONAL_HOURS = {EXTENDED: 3.85, CURRICULUM: 4.5}
RESERVE = 90 * 60


def stamp(seconds=None):
    return datetime.fromtimestamp(time.time() if seconds is None else seconds).astimezone().isoformat(
        timespec="seconds")


def experiments(base, output, stage1, endpoint):
    jobs = {}
    half = base["mixed_start_step"]

    def add(name, cfg, parent=None, rule=None):
        cfg = {**cfg, "output": str(output / name)}
        if parent is not None:
            cfg.update(parent=str(parent), sampling=rule, cosine_start_step=half,
                       cosine_min_lr=1e-5)
        jobs[name] = cfg
        return cfg

    fixed = add(CONTROL, base, stage1, "fixed")
    fixed.update(mixed_start_step=None, delta_range=[1, 1])
    for seed in SEEDS[1:]:
        cfg = {**base, "seed": seed, "control_seed": seed}
        original = add(f"s{seed}-variable", cfg)
        source = Path(original["output"]) / "stage1.pt"
        add(f"s{seed}-mixed-cosine", cfg, source, "mixed")
        add(f"s{seed}-anchored-cosine", cfg, source, "anchored")
    extended = add(EXTENDED, base, endpoint, "anchored")
    extended.update(steps=base["steps"] + half, cosine_start_step=base["steps"],
                    learning_rate=1e-5, cosine_min_lr=1e-6)
    add(CURRICULUM, base, stage1, "curriculum")
    return jobs


def controls(cfg, step):
    from variable_rate.experiments.run_improvements import sample

    rule = cfg["sampling"]
    q, delta = sample(cfg["control_seed"], step, rule == "anchored")
    if rule == "fixed":
        delta = 1.0
    elif rule == "curriculum":
        start = cfg["cosine_start_step"]
        # Five equal blocks; use the same uniform variate as the mixed branch.
        block = 1 + 5 * (step - start - 1) // (cfg["steps"] - start)
        delta **= block / 5
    return q, delta


def cosine(cfg, resume, progress, stopping):
    """Fork the exact parent, preserving both Adam states and all RNG streams."""
    import torch

    from balle2018.data import CropDataset, read_manifest
    from balle2018.model import build_model
    from balle2018.runtime import (
        choose_device,
        load_checkpoint,
        restore_rng,
        rng_state,
        save_checkpoint,
        sha256,
    )
    from balle2018.train import configure_optimizers, training_step, validate

    folder = Path(cfg["output"])
    folder.mkdir(exist_ok=True)
    start = cfg["cosine_start_step"]
    state = load_checkpoint(resume or cfg["parent"])
    if state["manifest_hashes"] != {k: sha256(cfg[k]) for k in ("train_manifest", "val_manifest")}:
        raise ValueError("Changed training split")
    if not resume:
        for key in ("seed", "control_seed", "model", "lambdas", "batch_size", "crop_size"):
            if state["config"][key] != cfg[key]:
                raise ValueError(f"Unexpected parent {key}")
        if state["step"] != start or state["phase"] != (
                "mixed" if start > (cfg["mixed_start_step"] or start) else "fixed"):
            raise ValueError("Unexpected parent stage")
        phase = "fixed" if cfg["sampling"] == "fixed" else "mixed"
        if state["phase"] != phase:
            state["phase_transitions"].append({"step": start + 1, "from": state["phase"],
                                               "to": phase,
                                               "elapsed_seconds": state["training_elapsed_seconds"]})
        # Only post-fork candidates compete, including for the separate 75k experiment.
        state.update(config=cfg, phase=phase, best=math.inf, parent_sha256=sha256(cfg["parent"]))
    elif state["parent_sha256"] != sha256(cfg["parent"]):
        raise ValueError("Parent changed on resume")
    device = choose_device(cfg["device"])
    data = CropDataset(cfg["train_manifest"], cfg["crop_size"])
    validation = read_manifest(cfg["val_manifest"])
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(state["model"])
    opt, aux = configure_optimizers(model, cfg)
    opt.load_state_dict(state["optimizer"])
    aux.load_state_dict(state["aux_optimizer"])
    # The 50k endpoint still carries the previous cosine cycle's initial_lr.
    opt.param_groups[0].update(lr=cfg["learning_rate"], initial_lr=cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg["steps"] - start, eta_min=cfg["cosine_min_lr"])
    if resume:
        scheduler.load_state_dict(state["scheduler"])
        opt.param_groups[0]["lr"] = scheduler.get_last_lr()[0]
    restore_rng(state["rng"])
    first, previous = state["step"], state["training_elapsed_seconds"]
    started = time.perf_counter()

    def save(name):
        state.update(model=model.state_dict(), optimizer=opt.state_dict(),
                     aux_optimizer=aux.state_dict(), scheduler=scheduler.state_dict(),
                     rng=rng_state(), training_elapsed_seconds=previous + time.perf_counter() - started)
        save_checkpoint(folder / name, state)

    if not resume:
        save("latest.pt")
    publish(folder / "config.json", cfg)
    for step in range(first + 1, cfg["steps"] + 1):
        q, d = controls(cfg, step)
        x = torch.stack([data[random.randrange(len(data))] for _ in range(cfg["batch_size"])]).to(
            device)
        lr = opt.param_groups[0]["lr"]
        metrics = training_step(model, x, q, d, cfg["lambdas"][q], opt, aux, cfg["clip_max_norm"])
        scheduler.step()
        state["step"] = step
        state["quality_updates"][q] += 1
        state["phase_updates"][state["phase"]] += 1
        state["anchors"] = state.get("anchors", 0) + int(d == 1)
        stop = stopping()
        if step == first + 1 or step % cfg["log_every"] == 0 or stop:
            row = {"step": step, "phase": state["phase"], "quality": q, "delta": d,
                   "lr": lr, "lambda": cfg["lambdas"][q], "anchors": state["anchors"],
                   "seconds_per_step": (time.perf_counter() - started) / (step - first), **metrics}
            with (folder / "train.jsonl").open("a") as log:
                print(json.dumps(row), file=log)
            progress(row)
        if step % cfg["validate_every"] == 0 or step == cfg["steps"]:
            loss, points = validate(model, validation, cfg["lambdas"], cfg["validation_deltas"],
                                    device)
            if not math.isfinite(loss):
                raise FloatingPointError("Non-finite validation loss")
            with (folder / "validation.jsonl").open("a") as log:
                print(json.dumps({"step": step, "phase": state["phase"], "loss": loss,
                                  "operating_points": points}), file=log)
            print(f"{folder.name} {step}: validation {loss:.6f}, lr={lr:g}", flush=True)
            if loss < state["best"]:
                state["best"] = loss
                save("best.pt")
        if step % cfg["save_every"] == 0 or step == cfg["steps"] or stop:
            save("latest.pt")
        if stop:
            break
    return state["step"]


def train_job(cfg, progress, stopping):
    from balle2018.runtime import sha256
    from balle2018.train import run
    from variable_rate.experiments.final_training import DELTAS, verify_checkpoint

    folder = Path(cfg["output"])
    resume, step = restore(cfg)
    if step < cfg["steps"]:
        if "parent" in cfg:
            step = cosine(cfg, resume, progress, stopping)
        else:
            run(cfg, resume=resume, on_log=progress, should_stop=stopping, save_initial=True)
            step = read(folder / "session.json")["end_step"]
    if step != cfg["steps"]:
        return None
    result = verify_checkpoint(cfg, deltas=DELTAS)
    if "parent" in cfg:
        result["parent_sha256"] = sha256(cfg["parent"])
    else:
        result["stage1_sha256"] = sha256(folder / "stage1.pt")
    publish(folder / "ready.json", result)
    return result


def plan():
    from balle2018.runtime import environment, sha256
    from variable_rate.experiments.final_training import check_data

    original = read(FINAL / "plan.json")
    stage1 = Path("variable_rate/runs/final/variable/stage1.pt")
    endpoint = Path("variable_rate/runs/improvements/anchored-cosine/latest.pt")
    parents = {
        str(stage1): read(stage1.parent / "coding-verification.json")["stage1_sha256"],
        str(endpoint): read(endpoint.parent / "coding-verification.json")["latest_sha256"],
    }
    for source, digest in {**original["sha256"], **parents}.items():
        if sha256(source) != digest:
            raise ValueError(f"Unexpected training input: {source}")
    check_data()
    jobs = experiments(original["jobs"]["variable"], TRAIN.relative_to(ROOT), stage1, endpoint)
    path = TRAIN / "plan.json"
    start = read(path)["started"] if path.exists() else time.time()
    sources = ["variable_rate/experiments/run_replications.py",
               "variable_rate/experiments/run_improvements.py",
               "variable_rate/runs/improvements/plan.json", "variable_rate/runs/final/plan.json"]
    result = {"started": start, "deadline": start + 24 * 3600, "jobs": jobs,
              "parents": parents, "environment": environment(),
              "sources": {source: sha256(source) for source in sources}}
    if path.exists() and read(path) != result:
        raise ValueError("Replication plan changed; inspect variable_rate/runs/replications/plan.json")
    publish(path, result)
    return result


def worker():
    state = {"pid": os.getpid(), "jobs": {}}
    request = TRAIN / "stop.request"

    def update(stage):
        state.update(stage=stage, updated=stamp())
        publish(TRAIN / "status.json", state)

    with worker_lock(TRAIN):
        request.unlink(missing_ok=True)
        update("checking inputs")
        try:
            import torch

            from balle2018.runtime import sha256

            subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
            os.environ.setdefault("MPLBACKEND", "Agg")
            spec = plan()
            deadline = spec["deadline"]
            state["deadline"] = stamp(deadline)
            torch.set_num_threads(4)
            for name, cfg in spec["jobs"].items():
                state["jobs"][name] = {"state": "pending", "steps": cfg["steps"],
                                       "step": cfg.get("cosine_start_step", 0)}

            def stopping():
                return request.exists() or time.time() >= deadline - RESERVE

            def progress(row):
                job.update(step=row["step"], seconds_per_step=row["seconds_per_step"],
                           loss=row["loss"])
                update(f"training {name}")

            for name, cfg in spec["jobs"].items():
                job = state["jobs"][name]
                folder = Path(cfg["output"])
                if (folder / "ready.json").exists():
                    receipt = read(folder / "ready.json")
                    if sha256(folder / "best.pt") != receipt["checkpoint_sha256"]:
                        raise ValueError(f"Selected weights changed: {name}")
                    job.update(state="verified", step=cfg["steps"], selected=receipt["selected_step"])
                    continue
                if stopping():
                    update("paused" if request.exists() else "cutoff")
                    return
                if name in OPTIONAL_HOURS and not (folder / "latest.pt").exists():
                    backlog = sum(j["state"] == "verified" and
                                  not (RESULTS / n / "completed.json").exists()
                                  for n, j in state["jobs"].items())
                    needed = OPTIONAL_HOURS[name] + .75 * max(0, backlog - 1)
                    if deadline - time.time() < needed * 3600:
                        job.update(state="skipped (time budget)")
                        continue
                if "parent" in cfg and cfg["parent"] not in spec["parents"]:
                    parent = Path(cfg["parent"])
                    if sha256(parent) != read(parent.parent / "ready.json")["stage1_sha256"]:
                        raise ValueError(f"Parent changed: {parent}")
                job.update(state="training")
                update(f"training {name}")
                receipt = train_job(cfg, progress, stopping)
                if receipt is None:
                    job.update(state="paused")
                    update("paused" if request.exists() else "cutoff")
                    return
                job.update(state="verified", step=cfg["steps"], selected=receipt["selected_step"])
                update(f"verified {name}")
            update("completed")
        except BaseException as exc:
            state["error"] = repr(exc)
            update("failed")
            raise


def status():
    for folder in (TRAIN, RESULTS):
        if not (folder / "status.json").exists():
            print(f"{folder.parent.name}: not started")
            continue
        info = read(folder / "status.json")
        print(f"{folder.parent.name}: {info['stage']} | active: {running(folder)} | {info['updated']}")
        if "deadline" in info:
            print("Overall deadline:", info["deadline"])
        for name, job in info.get("jobs", {}).items():
            evaluated = "evaluated" if (RESULTS / name / "completed.json").exists() else ""
            print(f"  {name:23} {job['step']:5}/{job['steps']} {job['state']:20} {evaluated}")
        if "error" in info:
            print(info["error"])


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    for flag in ("status", "background", "stop"):
        actions.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    if args.status:
        status()
    elif args.stop:
        for folder in (TRAIN, RESULTS):
            if running(folder):
                (folder / "stop.request").touch()
    else:
        TRAIN.mkdir(exist_ok=True)
        if args.background:
            launch(TRAIN, __file__)
        else:
            worker()
