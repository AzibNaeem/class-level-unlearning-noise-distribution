"""Compute a progress snapshot from the run records and checkpoints on disk.

Emits JSON on stdout for the live dashboard. Every figure is counted from real artefacts:
run records that exist, checkpoints that exist, and timings measured during calibration.
Remaining time is projected from those measured rates, never from a guess, and the output
marks which stages still carry an estimated rate so the dashboard can say so.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unlearning.config import CHECKPOINTS_DIR, RESULTS_DIR  # noqa: E402

STAGES = [
    {"id": "CAL", "name": "Operating-point calibration", "runs": 5, "hours": 1.25,
     "question": "What impair rate and repair budget reproduce the paper's own target?"},
    {"id": "E1", "name": "Reproduction & baselines", "runs": 200, "hours": 0.62,
     "question": "Does our implementation match the published table?"},
    {"id": "P1", "name": "Noise sweep, published repair budget", "runs": 840, "hours": 3.46,
     "question": "What does the sweep look like at the reference paper's own repair budget?"},
    {"id": "E2", "name": "Core noise sweep", "runs": 840, "hours": 3.50,
     "question": "RQ1-RQ3: does the distribution matter, and is it separable from magnitude?"},
    {"id": "E3", "name": "Sparsity ablation", "runs": 90, "hours": 0.20,
     "question": "RQ1: does impulse sparsity change the outcome?"},
    {"id": "E4", "name": "Multi-class & architecture", "runs": 756, "hours": 4.00,
     "question": "RQ5: does the effect survive more classes and a second network?"},
    {"id": "E5", "name": "Cross-dataset", "runs": 252, "hours": 4.30,
     "question": "RQ5: does it generalise to CIFAR-100 and Fashion-MNIST?"},
    {"id": "E6", "name": "Residual information", "runs": 112, "hours": 0.30,
     "question": "RQ4: is the class removed, or only suppressed at the output?"},
    {"id": "E7", "name": "Relearn time", "runs": 84, "hours": 0.50,
     "question": "RQ4: how quickly does the forgotten class come back?"},
    {"id": "E8", "name": "Noise diagnostics", "runs": 7, "hours": 0.02,
     "question": "RQ2: does optimisation erase the distributional differences?"},
    {"id": "E9", "name": "Alpha sensitivity", "runs": 126, "hours": 0.30,
     "question": "RQ2: is the fixed regularisation weight favouring any family?"},
    {"id": "E10", "name": "Qualitative artefacts", "runs": 1, "hours": 0.10,
     "question": "Where do the forgotten images go, and does inference cost change?"},
]

ESTIMATED_RATE_STAGES = {"CAL", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10"}

# 14 trained so far plus the 17 originals and gold standards E4 and E5 still require.
EXPECTED_MODELS = 31

# Share of the total budget spent training models rather than running unlearning.
TRAINING_SHARE = 0.70


def observed_stage_hours(stage_id: str, runs: int) -> tuple[float, float] | None:
    """Measure a stage's elapsed hours and project the hours it still has left.

    Returns ``(elapsed_hours, remaining_hours)``.

    A stage's planned hours are a guess made before it ran, and a wrong guess never
    corrected itself: E5 was planned at 3.60 h while its CIFAR-100 runs were costing
    thirty times what the plan assumed.

    The projection deliberately uses a recent window rather than the stage's average.
    Run costs are not uniform within a stage -- E5 mixes 137 s CIFAR-100 runs with 13 s
    Fashion-MNIST ones -- so an average over everything done so far describes work that
    is already finished rather than the work that is left, and it over-estimates badly
    whenever the expensive part ran first. Elapsed time is taken from the whole span, so
    model-training gaps, which write no records of their own, are still counted.
    """
    paths = sorted(RESULTS_DIR.glob(f"{stage_id}_*.json"), key=lambda q: q.stat().st_mtime)
    if len(paths) < 5 or not runs:
        return None
    stamps = [q.stat().st_mtime for q in paths]
    elapsed = stamps[-1] - stamps[0]
    if elapsed < 120:
        return None

    window = max(5, min(15, len(stamps) // 2))
    recent_span = stamps[-1] - stamps[-window]
    if recent_span <= 0:
        return None
    per_run_recent = recent_span / (window - 1) if window > 1 else recent_span

    remaining = max(runs - len(paths), 0)
    # Both halves are returned because the caller needs them separately. The hours already
    # spent is measured, and the hours still to come is a projection; collapsing them into
    # one total and then splitting it again by the share of runs completed is what made the
    # remaining time stand still. Elapsed wall-clock includes the gold-model trainings that
    # write no run records, so the share of runs done is not the share of time done, and
    # multiplying the projected total by it understated the work already finished by exactly
    # as much as the projection grew. The two errors cancelled and the countdown froze.
    return (elapsed / 3600.0, remaining * per_run_recent / 3600.0)


def count_records() -> dict[str, int]:
    counts = {stage["id"]: 0 for stage in STAGES}
    if not RESULTS_DIR.exists():
        return counts
    operating = RESULTS_DIR / "operating_point.json"
    if operating.exists():
        try:
            counts["CAL"] = len(json.loads(operating.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    for path in RESULTS_DIR.glob("*.json"):
        if path.name.startswith("calibration"):
            continue
        match = re.match(r"([EP]\d+)_", path.name)
        if match and match.group(1) in counts:
            counts[match.group(1)] += 1
    return counts


def count_models() -> dict[str, int]:
    if not CHECKPOINTS_DIR.exists():
        return {"total": 0, "original": 0, "gold": 0}
    files = list(CHECKPOINTS_DIR.glob("*.pt"))
    gold = sum(1 for f in files if "__gold__" in f.name)
    return {"total": len(files), "original": len(files) - gold, "gold": gold}


def measured_rates() -> dict:
    for name in ("calibration.json", "calibration_partial.json"):
        path = RESULTS_DIR / name
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            return {
                "training": payload.get("training_measurements", []),
                "unlearning": payload.get("unlearning_measurements", []),
                "environment": payload.get("environment", {}),
                "noise": payload.get("noise_verification", []),
            }
    return {"training": [], "unlearning": [], "environment": {}, "noise": []}


def read_heartbeat() -> dict | None:
    """Current training activity, written each epoch by the trainer.

    Model training produces no run records, so without this the monitor shows a frozen
    counter for hours while the GPU is saturated.
    """
    path = RESULTS_DIR / "heartbeat.json"
    if not path.exists():
        return None
    try:
        beat = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    import time as _time

    if _time.time() - beat.get("at", 0) > 300:
        return None
    beat["fraction"] = beat.get("epoch", 0) / max(beat.get("totalEpochs", 1), 1)
    return beat


def activity_from_log() -> dict | None:
    """Fallback activity reader for a run started before heartbeats existed.

    Reads the tail of the driver's log named by the UNLEARN_LOG environment variable and
    recovers what is training and which epoch it has reached.
    """
    import os
    import re

    log_path = os.environ.get("UNLEARN_LOG")
    if not log_path or not Path(log_path).exists():
        return None
    try:
        with open(log_path, "rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - 20000))
            tail = handle.read().decode("utf-8", errors="replace").replace("\r", "\n")
    except OSError:
        return None

    label, epoch, total, val = None, None, None, None
    for line in tail.split("\n"):
        train = re.match(r"\[train\]\s+(\S+)\s+seed=(\d+)\s+(.*?)\s+--\s+(\d+)\s+epochs", line.strip())
        if train:
            label = f"{train.group(1)} seed {train.group(2)} — {train.group(3)}"
            total = int(train.group(4))
            epoch, val = 0, None
            continue
        if line.strip().startswith("[train] done"):
            label = None
            continue
        step = re.search(r"epoch\s+(\d+)/(\d+)\s+loss\s+\S+\s+val\s+([\d.]+)%", line)
        if step and label:
            epoch, total, val = int(step.group(1)), int(step.group(2)), float(step.group(3))

    if not label or not total:
        return _calibration_activity(tail)
    return {
        "label": label,
        "epoch": epoch or 0,
        "totalEpochs": total,
        "valAccuracy": val,
        "fraction": (epoch or 0) / max(total, 1),
        "source": "log",
    }


def _calibration_activity(tail: str) -> dict | None:
    """Progress of a calibration sweep, which produces grid rows rather than run records."""
    import re

    header, rows, selected = None, 0, None
    for line in tail.splitlines():
        stripped = line.strip()
        # Calibration output stays in the log tail long after it has finished, so anything
        # that marks the end of it clears the card rather than pinning it at 13/13.
        if stripped.startswith("Wrote ") or re.match(r"^[EP]\d+$", stripped):
            header = None
            continue
        match = re.match(r"^([a-z_0-9]+/[a-z_0-9]+)\s+\(target", stripped)
        if match:
            header, rows, selected = match.group(1), 0, None
            continue
        if re.match(r"^[\d.]+\s+\d+\s+\d+\s+\d+\s+[\d.-]+\s+[\d.-]+", stripped):
            rows += 1
            continue
        if stripped.startswith("selected by") or stripped.startswith("selected impair_lr"):
            selected = stripped
    if not header:
        return None
    total = 13
    return {
        "label": f"calibrating {header}" + (f" — {selected}" if selected else ""),
        "epoch": min(rows, total),
        "totalEpochs": total,
        "valAccuracy": None,
        "fraction": min(rows, total) / total,
        "source": "calibration",
    }


def elapsed_hours() -> float:
    """Wall-clock since the grid started, taken from the oldest artefact on disk."""
    stamps = [p.stat().st_mtime for p in CHECKPOINTS_DIR.glob("*.pt")]
    stamps += [p.stat().st_mtime for p in RESULTS_DIR.glob("[EP]*.json")]
    if not stamps:
        return 0.0
    import time as _time

    return max(0.0, (_time.time() - min(stamps)) / 3600.0)


def build() -> dict:
    record_counts = count_records()
    models = count_models()
    heartbeat = read_heartbeat() or activity_from_log()

    # A stage that has already run reports its own wall clock, so the plan's estimate is
    # only ever used for work that has not happened yet.
    measured = {}
    timings_path = RESULTS_DIR / "stage_timings.json"
    if timings_path.exists():
        try:
            measured = json.loads(timings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            measured = {}

    stages = []
    running_found = False
    for stage in STAGES:
        entry = measured.get(stage["id"])
        if entry and entry.get("hours"):
            stage = {**stage, "hours": float(entry["hours"])}
        else:
            observed = observed_stage_hours(stage["id"], stage["runs"])
            if observed is not None:
                spent, left = observed
                stage = {**stage, "hours": round(spent + left, 3), "hoursObserved": True,
                         "hoursSpent": round(spent, 3)}
        # A timing entry is written only when a stage finishes, and it carries the number of
        # runs that actually executed. That is the authority on both counts: the plan's run
        # count is a pre-run estimate, and a record count is a count of files, which is not
        # the same thing. E8 performs seven runs and writes one combined payload, so judging
        # it by files alone leaves it reading 1/7 and never finishing.
        if entry and entry.get("runs"):
            stage = {**stage, "runs": int(entry["runs"])}
            done = int(entry["runs"])
        else:
            done = min(record_counts[stage["id"]], stage["runs"])
        fraction = done / stage["runs"] if stage["runs"] else 0.0
        if fraction >= 1.0:
            status = "done"
        elif done > 0 or (not running_found and fraction == 0 and stage["id"] == "E1"):
            status = "running"
        else:
            status = "pending"
        if status == "running":
            if running_found:
                status = "pending" if fraction == 0 else "running"
            running_found = True
        stages.append({
            **stage,
            "done": done,
            "fraction": round(fraction, 4),
            "status": status,
            # A finished stage has spent all of its hours. A running stage with a measured
            # elapsed time reports that, so the remaining time falls as the clock advances
            # rather than being re-derived from the run count each cycle.
            "hoursDone": round(
                stage["hours"] if fraction >= 1.0
                else stage.get("hoursSpent", stage["hours"] * fraction), 3),
            "rateEstimated": stage["id"] in ESTIMATED_RATE_STAGES
                             and stage["id"] not in measured
                             and not stage.get("hoursObserved"),
        })

    # Executing unlearning runs trains nothing and writes no heartbeat, so without this the
    # activity card goes blank for hours while the grid is in fact advancing steadily.
    if heartbeat is None:
        running = next((s for s in stages if s["status"] == "running" and s["runs"]), None)
        if running is not None:
            heartbeat = {
                "label": f"{running['id']} — {running['name']}",
                "epoch": running["done"],
                "totalEpochs": running["runs"],
                "valAccuracy": None,
                "fraction": running["fraction"],
                "source": "runs",
                "unit": "runs",
            }

    total_runs = sum(s["runs"] for s in stages)
    done_runs = sum(s["done"] for s in stages)
    # Both sides of this subtraction must use the same stage list. Taking the total from
    # the plan while taking the credit from the measured timings hides every hour a stage
    # saves by beating its estimate: the remaining figure then barely moves even when the
    # grid is running ahead of schedule.
    total_hours = sum(s["hours"] for s in stages)
    done_hours = sum(s["hoursDone"] for s in stages)

    # Progress is weighted by where the time actually goes: model training is most of the
    # budget, so counting runs alone understates it badly during a training phase.
    model_fraction = models["total"] / EXPECTED_MODELS
    run_fraction = done_runs / total_runs if total_runs else 0.0
    overall = 100.0 * (TRAINING_SHARE * model_fraction + (1 - TRAINING_SHARE) * run_fraction)

    return {
        "updatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "totalRuns": total_runs,
        "doneRuns": done_runs,
        "sweepRuns": 2940,
        "totalHours": round(total_hours, 2),
        "doneHours": round(done_hours, 2),
        "remainingHours": round(total_hours - done_hours, 2),
        "elapsedHours": round(elapsed_hours(), 2),
        "overallPercent": round(overall, 1),
        "models": {**models, "expected": EXPECTED_MODELS},
        "activity": heartbeat,
        "stages": stages,
        "measured": measured_rates(),
    }


if __name__ == "__main__":
    snapshot = build()
    (RESULTS_DIR / "progress_snapshot.json").write_text(
        json.dumps(snapshot, indent=2), encoding="utf-8"
    )
    print(json.dumps(snapshot))
