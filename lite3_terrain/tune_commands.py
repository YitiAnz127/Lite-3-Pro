"""Bounded, reward-based parameter search on development courses. Never uses the test seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import json
import math
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from .env import WalkEnv
from .evaluate import run_one
from .policy import CommandSettings, Controller
from .stress import StressEnv, STRESS_CASES, DEV_SEEDS

# Observable controller parameters. Motor torque limits and emergency stops stay active.
CANDIDATES = {
    "nominal": CommandSettings(),
    "slow": CommandSettings(0.30, 0.94, 0.29, 0.36),
    "high_step": CommandSettings(0.34, 1.20, 0.32, 0.39),
    "high_early": CommandSettings(0.29, 1.14, 0.30, 0.38),
    "low_brisk": CommandSettings(0.35, 0.82, 0.35, 0.42),
    "mid_quick": CommandSettings(0.33, 1.06, 0.345, 0.415),
    "high_quick": CommandSettings(0.315, 1.17, 0.35, 0.405),
    "gentle": CommandSettings(0.365, 0.89, 0.28, 0.37),
}


def episode_return(e):
    length = math.dist(e["origin_xyz_m"][:2], e["goal_xy_m"])
    fraction = float(np.clip(e["goal_progress_m"] / max(length, 0.1), -1, 1))
    return (
        8 * e["passed"]
        + 2 * fraction
        - 12 * e["collision"]
        - 16 * e["fallen"]
        - 0.015 * e["time_s"]
        - 0.0003 * e["work_j"]
        - 0.015 * e["command_variation"]
    )


def one(task):
    name, case, seed, stress, model = task
    with TemporaryDirectory() as tmp:
        episode = run_one(
            case,
            seed,
            "learned",
            model,
            Path(tmp),
            False,
            env_factory=StressEnv if stress else WalkEnv,
            controller_factory=partial(Controller, settings=CANDIDATES[name]),
        )
    unsafe = (
        episode["collision"]
        or episode["fallen"]
        or any(
            not episode["checks"].get(k, True)
            for k in ("feet_and_body_before_edge", "parked_during_outage")
        )
    )
    return dict(
        name=name,
        case=case,
        seed=seed,
        stress=stress,
        unsafe=unsafe,
        reward=episode_return(episode),
        **{
            k: episode[k]
            for k in (
                "passed",
                "fallen",
                "collision",
                "work_j",
                "command_variation",
                "time_s",
                "goal_progress_m",
                "checks",
            )
        }
    )


def run_panel(pool, names, panel, model, out):
    tasks = [(name, case, seed, stress, model) for name in names for stress, case, seed in panel]
    scores = {}
    with out.open("w", encoding="utf-8") as f:
        for row in pool.map(one, tasks):
            f.write(json.dumps(row) + "\n")
            f.flush()
            s = scores.setdefault(row["name"], dict(unsafe=0, passed=0, total=0, mean_return=0.0))
            s["unsafe"] += int(row["unsafe"])
            s["passed"] += int(row["passed"])
            s["total"] += 1
            s["mean_return"] += row["reward"]
    for s in scores.values():
        s["mean_return"] /= s["total"]
    return scores


def rank(scores):
    # Prioritise physical safety and mission completion, then reward to break ties.
    return sorted(
        scores, key=lambda k: (scores[k]["unsafe"], -scores[k]["passed"], -scores[k]["mean_return"])
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if (
        not args.model.is_file()
        or args.workers < 1
        or args.model.with_suffix(".controller.json").exists()
    ):
        p.error(
            "Expected a learned ONNX with no existing calibration sidecar and a positive worker count"
        )
    args.out.mkdir(parents=True, exist_ok=False)
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    search = [(True, c, s) for s in DEV_SEEDS for c in STRESS_CASES]
    search.extend((False, c, 641003) for c in ("indoor", "threshold"))
    confirmation = [(True, c, s) for s in (632017, 632041) for c in STRESS_CASES]
    confirmation.extend((False, c, 642013) for c in ("indoor", "threshold"))
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        fit = run_panel(pool, CANDIDATES, search, args.model, args.out / "search.jsonl")
        finalists = list(dict.fromkeys(["nominal", *rank(fit)[:2]]))
        print("Search panel", fit, "Finalists", finalists, flush=True)
        validation = run_panel(
            pool, finalists, confirmation, args.model, args.out / "confirmation.jsonl"
        )
    choice = rank(validation)[0]
    record = dict(
        method="bounded episodic return search",
        settings=asdict(CANDIDATES[choice]),
        selected=choice,
        candidates={k: asdict(v) for k, v in CANDIDATES.items()},
        search=fit,
        confirmation=validation,
    )
    (args.out / "selection.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    args.model.with_suffix(".controller.json").write_text(
        json.dumps({"settings": record["settings"], "selected": choice}, indent=2), encoding="utf-8"
    )
    print("Selected", choice, validation[choice], flush=True)


if __name__ == "__main__":
    main()
