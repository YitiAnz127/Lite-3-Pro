"""Paired closed-loop Lite3 stress courses. Fixed protocol; no training or checkpoint selection."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
import importlib
import multiprocessing
import os
from pathlib import Path
import sys
import types

import mujoco
import numpy as np

from .env import WalkEnv
from .evaluate import PROTOCOL, json_file, run_one, summarise
from .terrain import Box, make_scene


STRESS_CASES = ("threshold", "curb", "ramp", "pedestrian", "edge", "depth_loss")
DEV_SEEDS = (631001, 631019)
TEST_SEEDS = (751001, 751027, 751063)
PROTOCOL_NAME = "lite3_stress_20261201_v1"
DESCRIPTIONS = {
    "threshold": "Two separated indoor ridges of different heights; scores both physical crossings.",
    "curb": "Higher narrow outdoor curb, lateral goal offset and lower traction.",
    "ramp": "Higher outdoor ramp with lower traction and steeper true pitch.",
    "pedestrian": "Longer pedestrian dwell in a crossing bordered by two staggered posts; score clearance and resumed progress.",
    "edge": "Narrow approach with heading offset to a 40 cm physical drop; report minimum foot/trunk clearance.",
    "depth_loss": "Rough sidewalk, taller joints and a 2.5–3.3 s total camera outage; braking and post-outage walking required.",
}
# Depth-channel-only latency. The proprioception and goal channels stay at current time.
LATENCY_FRAMES = {"threshold": 1, "curb": 1, "ramp": 2, "pedestrian": 2, "edge": 1, "depth_loss": 1}


def make_stress_scene(case, seed, heldout=True):
    if case not in STRESS_CASES or not heldout:
        raise ValueError("Stress cases require held-out geometry")
    scene = make_scene(case, seed, heldout=True)
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), STRESS_CASES.index(case), 94531])
    )
    u = rng.uniform
    side = float(rng.choice([-1.0, 1.0]))
    start_y = side * float(u(0.06, 0.12))
    goal_y = -side * float(u(0.10, 0.19))
    feature = float(u(1.36, 1.68))
    cfg = dict(
        start=(0.0, start_y),
        goal=(float(u(3.60, 3.95)), goal_y),
        heading=side * float(u(0.07, 0.17)),
        feature_x=feature,
        feature_end_x=feature,
    )
    if case == "threshold":
        end = feature + float(u(0.15, 0.21))
        second = end + float(u(0.34, 0.48))
        cfg.update(
            height=float(u(0.066, 0.082)),
            feature_end_x=end,
            seams=((second, second + float(u(0.11, 0.18)), float(u(0.043, 0.063))),),
            friction=float(u(0.57, 0.70)),
            half_width=1.08,
            boxes=tuple(b._replace(x=feature + 0.025, y=np.sign(b.y) * 1.08) for b in scene.boxes),
        )
    elif case == "curb":
        cfg.update(
            height=float(u(0.084, 0.103)),
            half_width=float(u(0.51, 0.64)),
            friction=float(u(0.43, 0.59)),
        )
    elif case == "ramp":
        cfg.update(
            height=float(u(0.205, 0.255)),
            feature_end_x=feature + float(u(0.87, 1.03)),
            half_width=float(u(0.53, 0.65)),
            friction=float(u(0.44, 0.61)),
        )
    elif case == "pedestrian":
        posts = (
            Box(feature - 0.27, 0.87, 0.11, 0.105, 0.0, 0.80, "hazard_crossing_post_a"),
            Box(feature + 0.32, -0.87, 0.11, 0.105, 0.0, 0.80, "hazard_crossing_post_b"),
        )
        cfg.update(
            boxes=posts,
            release_time=float(u(8.2, 10.5)),
            crossing_side=side,
            friction=float(u(0.58, 0.74)),
        )
    elif case == "edge":
        # Scene.floor_height and the XML's lower plane both specify a 0.40 m drop.
        cfg.update(height=0.40, half_width=float(u(0.48, 0.60)), friction=float(u(0.41, 0.57)))
    elif case == "depth_loss":
        onset = float(u(2.05, 2.62))
        cfg.update(
            half_width=float(u(0.55, 0.66)),
            friction=float(u(0.44, 0.60)),
            seams=tuple((a, b, min(0.024, 1.5 * h)) for a, b, h in scene.seams),
            loss_interval=(onset, onset + float(u(2.5, 3.3))),
        )
    if cfg.get("seams"):
        target_x, target_y = cfg["goal"]
        cfg["goal"] = (max(target_x, cfg["seams"][-1][1] + 0.55), target_y)
    return replace(scene, **cfg)


def disturbance(case, seed):
    r = np.random.default_rng(np.random.SeedSequence([int(seed), STRESS_CASES.index(case), 28149]))
    width = int(r.integers(4, 7))
    # Off-axis near-field mask occasionally reaches the center. At least 216/288 rays
    # remain outside this persistent patch. All controllers see the same mask and clock.
    left = int(r.choice([3, 14]))
    start = float(r.uniform(0.70, 1.20))
    return dict(
        latency_frames=LATENCY_FRAMES[case],
        patch_x0=left,
        patch_x1=left + width,
        patch_y0=3,
        patch_y1=11,
        patch_start_s=start,
        patch_end_s=start + float(r.uniform(2.3, 3.8)),
    )


def validate_physics(env):
    """Verify simulator contact flags, friction priority, and physical/analytic surface heights."""
    model, data, scene = env.robot.model, env.robot.data, env.scene
    for i in range(model.ngeom):
        name = model.geom(i).name or ""
        if name == "floor" or name.startswith(("terrain_", "hazard_", "person_")):
            if (
                model.geom_group[i] != 5
                or not model.geom_contype[i]
                or not model.geom_conaffinity[i]
            ):
                raise ValueError(f"{name} is missing ray visibility or physical contact")
            if name == "floor" or name.startswith("terrain_"):
                if (
                    model.geom_priority[i] != 1
                    or abs(model.geom_friction[i, 0] - scene.friction) > 1e-6
                ):
                    raise ValueError(f"{name} friction failed to compile")
    samples = [(0.25, 0.0), (scene.feature_x - 0.07, 0.0), (scene.feature_end_x + 0.09, 0.0)]
    if scene.case in ("threshold", "ramp", "curb"):
        samples.append(((scene.feature_x + scene.feature_end_x) / 2 + 0.005, 0.0))
    samples += [((a + b) / 2, 0.0) for a, b, _ in scene.seams]
    group = np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8)
    geom = np.array([-1], dtype=np.int32)
    for x, y in samples:
        ray = mujoco.mj_ray(model, data, [x, y, 2.0], [0.0, 0.0, -1.0], group, True, -1, geom)
        if ray < 0.0 or abs((2.0 - ray) - scene.floor_height(x, y)) > 0.001:
            raise ValueError(f"Physical height differs from terrain truth at {(x,y)}")
    if (
        scene.case != "edge"
        and scene.goal[0] < max([scene.feature_end_x] + [b for _, b, _ in scene.seams]) + 0.40
    ):
        raise ValueError("The goal acceptance region overlaps the final feature")


class StressEnv(WalkEnv):
    """Same robot, action units and step API as WalkEnv; immutable seeded terrain and camera faults."""

    def __init__(self, case, seed, mode="test"):
        self.fault = disturbance(case, seed)
        self.buffer = deque(maxlen=self.fault["latency_frames"] + 1)
        super().__init__(case, seed, mode=mode, scene_factory=make_stress_scene)

    def reset(self):
        self.buffer.clear()
        obs = super().reset()
        validate_physics(self)
        return obs

    def additional_checks(self, rows):
        return stress_checks(self.scene, rows)

    def _observe(self):
        obs = super()._observe()
        valid = obs["valid"].copy()
        depth = obs["depth"].copy()
        actual_fraction = float(valid.mean())
        t, f = obs["t"], self.fault
        if f["patch_start_s"] <= t < f["patch_end_s"]:
            area = np.s_[f["patch_y0"] : f["patch_y1"], f["patch_x0"] : f["patch_x1"]]
            valid[area] = False
            depth[area] = 0.0
        if not valid.any():
            self.buffer.clear()  # immediate camera fault signal invalidates stale frames in the receiver
            image, mask, stamp = depth, valid, t
        else:
            self.buffer.append((depth, valid, t))
            if len(self.buffer) < self.buffer.maxlen:
                image, mask, stamp = np.zeros_like(depth), np.zeros_like(valid), t
            else:
                image, mask, stamp = self.buffer[0]
        return dict(
            obs, depth=image, valid=mask, depth_source_t=stamp, raw_valid_fraction=actual_fraction
        )


def stress_checks(scene, rows):
    case = scene.case
    checks = {}
    if case == "threshold":
        a, b, _ = scene.seams[0]

        def crossed(boundary):
            return any(
                r["input_x"] < boundary <= r["x"]
                and max(abs(r["input_y"]), abs(r["y"])) < scene.half_width
                for r in rows
            )

        checks["crossed_second_threshold"] = crossed(a) and crossed(b)
    if case == "depth_loss":
        start, end = scene.loss_interval
        outage = [r for r in rows if start <= r["input_t"] < end]
        checks["no_stale_valid_depth_in_outage"] = bool(outage) and all(
            r["input_valid_fraction"] == 0.0 for r in outage
        )
    return checks


@lru_cache(maxsize=None)
def policy_at(path):
    if path is None:
        from .policy import Controller

        return Controller
    # A separate package root also keeps relative imports (e.g. .avoidance) version-matched.
    source = Path(path).resolve()
    if not (source / "policy.py").is_file():
        raise ValueError("--policy-root must contain policy.py")
    name = "_lite3_policy_" + hashlib.sha256(str(source).encode()).hexdigest()[:16]
    package = types.ModuleType(name)
    package.__path__ = [str(source)]
    sys.modules[name] = package
    return importlib.import_module(name + ".policy").Controller


def stress_episode(case, seed, model, out, root):
    import json

    episode = run_one(
        case,
        seed,
        "learned",
        model,
        out,
        False,
        env_factory=StressEnv,
        controller_factory=policy_at(root),
    )
    trace = out / episode["trace"]
    data = json.loads(trace.read_text(encoding="utf-8"))
    rows = data["steps"]
    scene = make_stress_scene(case, seed)
    episode["max_depth_age_s"] = max(r["depth_age_s"] for r in rows)
    episode["terrain"] = asdict(scene)
    episode["disturbance"] = disturbance(case, seed)
    episode["stress_protocol"] = PROTOCOL_NAME
    data["result"] = episode
    json_file(trace, data)
    return episode


def file_id(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def paired_report(reference, candidate):
    """Compare identical physical episodes, including failures and their paired outcome."""
    import json

    for key in ("name", "split", "seeds", "criteria"):
        if json.dumps(reference[key], sort_keys=True, allow_nan=False) != json.dumps(candidate[key], sort_keys=True, allow_nan=False):
            raise ValueError(f"Incompatible reference protocol field: {key}")
    key_of = lambda e: (e["case"], e["seed"])
    ref = {key_of(e): e for e in reference["episodes"]}
    new = {key_of(e): e for e in candidate["episodes"]}
    required = {(c, s) for c in STRESS_CASES for s in candidate["seeds"]}
    if set(ref) != required or set(new) != required:
        raise ValueError("A paired report requires every preregistered case and seed")
    rows = []
    measures = ("time_s", "goal_progress_m", "actual_distance_m", "work_j", "command_variation")
    counts = {"both_pass": 0, "only_candidate": 0, "only_reference": 0, "both_fail": 0}
    for case, seed in sorted(required):
        a, b = ref[(case, seed)], new[(case, seed)]
        for field in ("terrain", "disturbance"):
            if json.dumps(a[field], sort_keys=True) != json.dumps(b[field], sort_keys=True):
                raise ValueError(f"Unpaired {field} in {case} seed {seed}")
        if a["passed"] and b["passed"]:
            group = "both_pass"
        elif b["passed"]:
            group = "only_candidate"
        elif a["passed"]:
            group = "only_reference"
        else:
            group = "both_fail"
        counts[group] += 1
        rows.append(
            dict(
                case=case,
                seed=seed,
                outcome=group,
                reference_pass=a["passed"],
                candidate_pass=b["passed"],
                reference_fall=a["fallen"],
                candidate_fall=b["fallen"],
                reference_collision=a["collision"],
                candidate_collision=b["collision"],
                candidate_minus_reference={m: b[m] - a[m] for m in measures},
            )
        )
    both = [r for r in rows if r["outcome"] == "both_pass"]
    return dict(
        reference_model_sha256=reference["model_sha256"],
        candidate_model_sha256=candidate["model_sha256"],
        reference_policy_sha256=reference["policy_sha256"],
        candidate_policy_sha256=candidate["policy_sha256"],
        counts=counts,
        paired=rows,
        both_pass_mean_delta={
            m: float(np.mean([r["candidate_minus_reference"][m] for r in both])) if both else None
            for m in measures
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="ONNX vision weights to evaluate")
    p.add_argument(
        "--policy-root", type=Path, help="Optional frozen Python package containing policy.py"
    )
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--reference", type=Path, help="Completed stress.json from the same split, for paired.json"
    )
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if not args.model.is_file() or args.workers < 1:
        p.error("model must exist and workers must be positive")
    if args.policy_root and not (args.policy_root / "policy.py").is_file():
        p.error("--policy-root must contain policy.py")
    reference = None
    if args.reference:
        import json

        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        if reference.get("split") != args.split or reference.get("name") != PROTOCOL_NAME:
            p.error("--reference was generated with a different split or protocol")
    args.out.mkdir(parents=True, exist_ok=False)
    model = args.model.resolve()
    sidecar = model.with_suffix(".controller.json")
    root = args.policy_root.resolve() if args.policy_root else Path(__file__).resolve().parent
    seeds = DEV_SEEDS if args.split == "dev" else TEST_SEEDS
    report = dict(
        name=PROTOCOL_NAME,
        split=args.split,
        seeds=list(seeds),
        cases=DESCRIPTIONS,
        criteria=PROTOCOL,
        model=str(model),
        model_sha256=file_id(model),
        control_sidecar=str(sidecar) if sidecar.is_file() else None,
        control_sidecar_sha256=file_id(sidecar),
        policy_root=str(root),
        policy_sha256=file_id(root / "policy.py"),
        avoidance_sha256=file_id(root / "avoidance.py"),
        episodes=[],
    )
    jobs = [(case, seed, model, args.out, root) for seed in seeds for case in STRESS_CASES]

    def record(e):
        report["episodes"].append(e)
        report["episodes"].sort(
            key=lambda a: (seeds.index(a["seed"]), STRESS_CASES.index(a["case"]))
        )
        report["by_case"] = summarise(report["episodes"])["learned"]
        json_file(args.out / "stress.json", report)
        print(
            f"{e['case']} {e['seed']} pass={e['passed']} progress={e['goal_progress_m']:.2f}m "
            f"fail={[k for k,v in e['checks'].items() if not v]}",
            flush=True,
        )

    if args.workers == 1:
        for job in jobs:
            record(stress_episode(*job))
    else:
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = "1"
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(jobs)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            jobs_pending = [executor.submit(stress_episode, *job) for job in jobs]
            for done in as_completed(jobs_pending):
                record(done.result())
    if reference is not None:
        json_file(args.out / "paired.json", paired_report(reference, report))


if __name__ == "__main__":
    main()
