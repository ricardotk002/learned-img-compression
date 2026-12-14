"""Sequential M4 training: --check, --smoke, --background, --status or --stop."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from balle2018.runtime import ROOT
from variable_rate.experiments import FINAL


def read(path):
    return json.loads(path.read_text())


def publish(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def running(root):
    lock = root / "worker.lock"
    if not lock.exists():
        return False
    with lock.open() as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def check_workspace(root):
    # Analysis can read the historical files. A new worker must never write a new
    # status, log or plan into a queue bound to the standalone implementation.
    plan = FINAL / "plan.json"
    if root.name.startswith("final-smoke-") or root.parent.name.startswith("final-smoke-"):
        return
    if plan.exists() and "common/train.py" in read(plan)["sha256"]:
        raise SystemExit("Archived M4 experiment. Use a clean checkout for a new queue.")


@contextmanager
def worker_lock(root):
    if root.is_relative_to(ROOT / "variable_rate/runs") or root.is_relative_to(
            ROOT / "variable_rate/results"):
        check_workspace(root)
    with (root / "worker.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A final training worker is already running.") from None
        yield


def show_status(root):
    if not (root / "status.json").exists():
        print("No final training session yet.")
        return
    state = read(root / "status.json")
    active = running(root)
    print(f"{state['state']} | PID {state['pid']} | updated {state['updated']}")
    if not active and state["state"] not in ("completed", "paused", "failed"):
        print("Worker no longer active. Restart with --background to recover.")
    remaining = 0
    for name, job in state["jobs"].items():
        print(f"{name:24} {job['state']:12} {job['step']:5}/{job['steps']} "
              f"{job.get('phase', ''):6} {job.get('checkpoint', '')}")
        remaining += (job["steps"] - job["step"]) * job["seconds_per_step"]
    if remaining:
        print(f"Estimated training left: {remaining / 3600:.1f} hours (pilot/live rates)")
    if "error" in state:
        print(state["error"])


def restore(cfg):
    """Only recover states produced under this exact experiment plan."""
    from balle2018.runtime import load_checkpoint

    output = Path(cfg["output"])
    latest = output / "latest.pt"
    if not latest.exists():
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Inspect {output}: nonempty but no recoverable checkpoint")
        return None, 0
    saved = load_checkpoint(latest)
    if saved["config"] != cfg or not 0 <= saved["step"] <= cfg["steps"]:
        raise ValueError(f"Unexpected checkpoint in {output}")
    step = saved["step"]
    # A crash can leave an uncheckpointed suffix, including a partial JSON line.
    for name in ("train.jsonl", "validation.jsonl"):
        path = output / name
        if not path.exists():
            continue
        with path.open("r+b") as log:
            while line := log.readline():
                if not line.endswith(b"\n") or json.loads(line)["step"] > step:
                    log.truncate(log.tell() - len(line))
                    break
    return latest, step


def execute(root, jobs, state, update):
    from balle2018.data import read_manifest
    from balle2018.runtime import sha256
    from balle2018.train import run
    from variable_rate.experiments.final_training import preview, verify_checkpoint

    def stopping():
        return (root / "stop.request").exists()

    def progress(record):
        job.update(step=record["step"], phase=record["phase"], loss=record["loss"])
        if record["step"] - start >= 100:
            job["seconds_per_step"] = record["seconds_per_step"]
        update("training")

    def validation(model, step, records, output):
        if step == cfg["validate_every"] or step % 5000 == 0 or step == cfg["steps"]:
            preview(model, step, records, output, source)

    for name, cfg in jobs.items():
        job = state["jobs"][name]
        output = Path(cfg["output"])
        receipt = output / "coding-verification.json"
        if receipt.exists():
            verified = read(receipt)
            if sha256(output / "best.pt") != verified["checkpoint_sha256"]:
                raise ValueError(f"Selected checkpoint changed in {output}")
            job.update(state="completed", step=cfg["steps"], checkpoint="verified")
            continue
        if stopping():
            return "paused"
        resume, start = restore(cfg)
        job.update(state="training", step=start)
        update("training")
        if start < cfg["steps"]:
            source = read_manifest(cfg["val_manifest"])[0]
            print(f"Starting {name} at {start}/{cfg['steps']}", flush=True)
            run(cfg, resume=resume, on_log=progress, on_validation=validation,
                should_stop=stopping, save_initial=True)
            job["step"] = read(output / "session.json")["end_step"]
            if job["step"] != cfg["steps"] or stopping():
                job["state"] = "paused"
                return "paused"
        job["state"] = "verifying"
        update("verifying")
        result = verify_checkpoint(cfg)
        print(f"Verified {name}: {result}", flush=True)
        job.update(state="completed", checkpoint="verified")
        update("between runs")
    return "completed"


def worker(root, smoke=False):
    state = {"pid": os.getpid(), "jobs": {}}

    def update(stage):
        state.update(state=stage, updated=datetime.now().astimezone().isoformat(timespec="seconds"))
        publish(root / "status.json", state)

    with worker_lock(root):
        (root / "stop.request").unlink(missing_ok=True)
        update("checking inputs")
        caffeinate = None
        try:
            from balle2018.runtime import environment, sha256
            from variable_rate.experiments.final_training import (
                MANIFESTS,
                check_data,
                experiments,
                smoke_jobs,
            )

            if smoke:
                jobs = smoke_jobs(root)
            else:
                caffeinate = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
                jobs = experiments()
                check_data()
            sources = ["balle2018/train.py", "balle2018/model.py", "balle2018/data.py",
                       "balle2018/losses.py", "balle2018/runtime.py", "balle2018/codec.py",
                       "balle2018/bitstream.py", "variable_rate/model.py", "requirements.txt",
                       "balle2018/requirements-repro.txt", "variable_rate/experiments/__init__.py",
                       "variable_rate/experiments/final_training.py",
                       "variable_rate/experiments/run_final_experiments.py"]
            if not smoke:
                sources.extend(str(p) for p in sorted(MANIFESTS.glob("*.json")))
            plan = {"jobs": jobs, "environment": environment(),
                    "sha256": {p: sha256(p) for p in sources}}
            if (root / "plan.json").exists():
                if read(root / "plan.json") != plan:
                    raise ValueError("Training inputs differ from the saved plan. Check plan.json.")
            else:
                publish(root / "plan.json", plan)
            for name, cfg in jobs.items():
                state["jobs"][name] = {"state": "pending", "step": 0, "steps": cfg["steps"],
                                       "seconds_per_step": 0.217 if name.startswith("baseline")
                                       else 0.242}
            outcome = execute(root, jobs, state, update)
            update(outcome)
            print(f"{outcome}: {root}", flush=True)
        except BaseException as exc:
            state["error"] = repr(exc)
            update("failed")
            raise
        finally:
            if caffeinate is not None and caffeinate.poll() is None:
                caffeinate.terminate()
                caffeinate.wait()


def launch(root=FINAL, script=__file__):
    check_workspace(root)
    if running(root):
        raise SystemExit(f"A worker is already running in {root}.")
    log_path = root / "worker.log"
    with log_path.open("a") as log:
        module = f"variable_rate.experiments.{Path(script).stem}"
        child = subprocess.Popen([sys.executable, "-u", "-m", module], cwd=ROOT,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    for _ in range(100):
        if child.poll() is not None:
            if child.returncode:
                raise SystemExit(f"Worker failed; inspect {log_path}")
            break
        if (root / "status.json").exists() and read(root / "status.json")["pid"] == child.pid:
            break
        time.sleep(0.1)
    print(f"Worker PID {child.pid}; log: {log_path}")


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for action in ("check", "smoke", "background", "status", "stop"):
        group.add_argument("--" + action, action="store_true")
    args = parser.parse_args()
    if args.status:
        show_status(FINAL)
    elif args.stop:
        if not running(FINAL):
            raise SystemExit("No active worker.")
        (FINAL / "stop.request").touch()
        print("Pause requested; wait for --status to show paused before resuming.")
    elif args.check:
        from variable_rate.experiments.final_training import check_data, experiments

        jobs = experiments()
        check_data()
        print(f"{len(jobs)} experiments, {sum(c['steps'] for c in jobs.values())} total updates")
    elif args.smoke:
        (ROOT / "variable_rate/runs").mkdir(exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="final-smoke-", dir=ROOT / "variable_rate/runs"))
        worker(root, smoke=True)
    else:
        FINAL.mkdir(parents=True, exist_ok=True)
        if args.background:
            launch()
        else:
            worker(FINAL)


if __name__ == "__main__":
    main()
