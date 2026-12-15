"""Lightweight progress reporting. The status command needs only the standard library."""

import csv
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from statistics import median
from time import sleep, time
from typing import NamedTuple, Optional

# Seconds per Kodak image on the four-thread M4 pilot. Only used until we
# observe batch intervals; metrics and matching run once, not once per repeat.
CODEC = {"balle2017": 0.95, "balle2018": 0.28, "variable": 0.29, "elic": 3.2,
         "mlicpp": 2.4, "jpeg": 0.002, "jpeg2000": 0.14}
SEARCH = {"variable": 0.41, "jpeg": 0.011, "jpeg2000": 0.32}
PIXELS = {"kodak": 768 * 512, "tecnick": 1200 * 1200}


class Snapshot(NamedTuple):
    done: int
    total: int
    remaining: float
    current: Optional[str]
    last_save: float
    reused: int


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def stage(path, name, detail="", done=0, total=0):
    if path is not None:
        write_json(path, {"name": name, "detail": detail, "done": done, "total": total})


def steps(items, path, name, detail, per_item=1):
    """Advance only after the caller finishes the work for each item."""
    if path is None:
        yield from items
        return
    items = list(items)
    total = len(items) * per_item
    stage(path, name, detail, 0, total)
    for i, item in enumerate(items, start=1):
        yield item
        stage(path, name, detail, i * per_item, total)


def workload(images, models, match_targets, timing_repeats):
    """The part of a resume plan needed for counting and estimating work."""
    return {
        "images": list(images), "repeats": timing_repeats,
        "models": {name: {"family": spec["model"], "presets": len(spec["presets"]),
                          "matches": len(match_targets[name])} for name, spec in models.items()},
    }


def read_queue(output, datasets):
    cache = output / ".cache"
    path = cache / "queue.json"
    queue = json.loads(path.read_text()) if path.exists() else {"datasets": {}}
    # A queued extension can supersede the earlier published dataset.
    # Other datasets and older runs may have only the individual plans.
    for name in datasets:
        if name in queue["datasets"]:
            continue
        plan = cache / name / "plan.json"
        if not plan.exists():
            plan = output / name / "protocol.json"
        if plan.exists():
            info = json.loads(plan.read_text())
            queue["datasets"][name] = workload(info["images"], info["models"], info["match_targets"],
                                               info["timing_repeats"])
    return queue


def running(lock):
    """FileLock leaves the file behind; test the lock without creating or truncating it."""
    import fcntl

    try:
        with lock.open() as stream:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def worker_details(pid):
    if not pid:
        return ""
    try:
        stats = subprocess.check_output(["ps", "-p", str(pid), "-o", "%cpu=", "-o", "etime="],
                                        text=True, stderr=subprocess.DEVNULL, timeout=2)
        cpu, elapsed = stats.split()
        return f" · PID {pid} · CPU {cpu}% · worker elapsed {elapsed}"
    except (OSError, subprocess.SubprocessError, ValueError):
        return f" · PID {pid}"


def batch_times(folder, count, expected=None):
    # A numbered JSON file is published atomically after *all* settings for
    # this image. Ignore partial files, complexity.json and out-of-range indices.
    stamps = {}
    for path in folder.glob("[0-9][0-9][0-9][0-9].json"):
        if int(path.stem) < count and (expected is None or len(json.loads(path.read_text())) == expected):
            stamps[int(path.stem)] = path.stat().st_mtime
    return stamps


def snapshot(output, dataset, job, calibration):
    images = job["images"]
    count = len(images)
    cache = output / ".cache" / dataset
    # While extending, the published CSV still describes the smaller run.
    # Only models receiving new matches can have partially populated batches.
    previous = {}
    folder = output / dataset
    if (folder / "per_image.csv").is_file() and (folder / "protocol.json").is_file():
        info = json.loads((folder / "protocol.json").read_text())
        previous = workload(info["images"], info["models"], info["match_targets"], info["timing_repeats"])["models"]
    done = total = seconds = last_save = reused = 0
    current = None
    for name, spec in job["models"].items():
        family = spec["family"]
        points = spec["presets"] + spec["matches"]
        base = previous.get(name, {})
        existing = base.get("presets", 0) + base.get("matches", 0)
        partial = 0 < existing < points
        stamps = batch_times(cache / name, count, points if partial else None)
        if existing < points:
            last_save = max(last_save, max(stamps.values(), default=0))
        saved = count if existing == points else len(stamps)
        reused += existing * count
        done += existing * count + saved * (points - existing)
        total += count * points

        # Use wall time between adjacent image commits, so search, metrics and
        # I/O count too. A median limits the effect of pauses and resumed jobs.
        intervals = [t - stamps[i - 1] for i, t in stamps.items()
                     if i - 1 in stamps and t > stamps[i - 1]]
        work = points - existing if partial else points
        searches = spec["matches"] - base.get("matches", 0) if partial else spec["matches"]
        pilot = (work * (CODEC[family] * job["repeats"] + 0.07)
                 + searches * SEARCH.get(family, 0)) * PIXELS[dataset] / PIXELS["kodak"]
        if len(intervals) >= 3:
            per_image = median(intervals)
            calibration[family].append(per_image / pilot)
        else:
            per_image = pilot * median(calibration[family] or [1])
        seconds += (count - saved) * per_image
        if saved < count and current is None:
            index = next(i for i in range(count) if i not in stamps)
            current = f"{name} · image {index + 1}/{count} ({images[index]})"
    return Snapshot(done, total, seconds, current, last_save, reused)


def bar(label, done, total, unit="measurements"):
    fraction = done / total
    blocks = int(20 * fraction)
    return (f"{label:<8} [{'#' * blocks}{'-' * (20 - blocks)}] {fraction:6.1%}   "
            f"{done:>5,}/{total:,} {unit} · {total - done:,} left")


def report_status(output, datasets, phase):
    name = phase.get("name")
    if name == "Evaluation":
        print("Comparisons and figures: queued after evaluation.")
    elif name in ("Comparisons", "Figures"):
        print(f"{name}: {phase['detail']}")
        if phase["total"]:
            print(bar("Progress", phase["done"], phase["total"], "tasks"))
        print("Figures: queued." if name == "Comparisons" else "Comparison tables: complete.")
    elif name == "Complete":
        for dataset in datasets:
            folder = output / dataset
            if not (folder / "bd_rate.csv").exists():
                continue
            counts = []
            for table in ("bd_rate", "statistics"):
                with (folder / f"{table}.csv").open(newline="", encoding="utf-8") as stream:
                    counts.append(sum(1 for _ in csv.DictReader(stream)))
            print(f"{dataset.title()}: {counts[0]} BD-rate comparisons · {counts[1]} paired tests")
        print("Comparisons and figures: complete.")


def show_status(output, datasets):
    queue = read_queue(output, datasets)
    active = running(output / ".cache/run.lock")
    stage_file = output / ".cache/stage.json"
    phase = json.loads(stage_file.read_text()) if stage_file.is_file() else {}
    calibration = defaultdict(list)
    results = {}
    for name, job in queue["datasets"].items():
        results[name] = snapshot(output, name, job, calibration)
    if not any(name in datasets for name in results):
        print(f"No saved evaluation for {', '.join(datasets)} in {output}.")
        return

    now = time()
    current = next((name for name, row in results.items() if row.current), None)
    incomplete = current or (phase and phase["name"] != "Complete")
    state = "RUNNING" if active else ("INCOMPLETE" if incomplete else "COMPLETE")
    print(f"Benchmark: {state}" + (worker_details(queue.get("pid")) if active else ""))
    if phase.get("name") == "Stopped":
        print(f"Stopped: {phase['detail']}")
    if current:
        started = (output / ".cache" / current / "plan.json").exists()
        label = "Current" if active and started else "Next"
        print(f"{label}: {current.title()} / {results[current].current}")
        last_save = max(row.last_save for row in results.values())
        if last_save:
            print(f"Last batch saved {timedelta(seconds=max(0, int(now - last_save)))} ago")
    elif active and phase.get("name") == "Evaluation":
        print("All measurements saved; finalizing results.")

    done = total = seconds = 0
    for name, row in results.items():
        seconds += row.remaining
        if name not in datasets:
            continue
        done += row.done
        total += row.total
        print(bar(name.title(), row.done, row.total))
        if 0 < row.reused < row.total:
            print(bar("New", row.done - row.reused, row.total - row.reused))
        if row.remaining:
            if active:
                eta = datetime.fromtimestamp(now + seconds).astimezone()
                print(f"         Estimated finish: {eta:%a %I:%M %p %Z} (~{timedelta(seconds=round(seconds))} from now)")
            else:
                print(f"         Estimated work left: ~{timedelta(seconds=round(row.remaining))}")
    print(bar("Overall", done, total))
    if done < total:
        print("Estimates use saved batch times and scaled M4 pilot timings; reports are excluded.")
    if queue.get("report"):
        report_status(output, datasets, phase)
    return active


def watch(output, datasets):
    try:
        while True:
            if sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            if not show_status(output, datasets):
                break
            print("Refreshing every 15s · Ctrl+C closes this view only.", flush=True)
            sleep(15)
    except KeyboardInterrupt:
        print()
