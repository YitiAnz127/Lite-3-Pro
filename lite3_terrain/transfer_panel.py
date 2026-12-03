"""Prospectively frozen, independent 24-episode physical transfer panel for Lite3.

Use 'freeze' to check the compiled geometry. Only compare strategies with unchanged
protocol, geometry, observations and runtime. No world truth is returned to a controller.
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import re

import mujoco
import numpy as np
import onnxruntime as ort

from .acceptance import fixed_reward, load_controller, summary
from .env import WalkEnv
from .evaluate import PROTOCOL, episode_metrics, json_file, run_one
from .stress import StressEnv
from .terrain import Box, make_scene


VERSION = "lite3_transfer_4900_v1"
SEEDS = (49000019, 49000057, 49000103, 49000139)
LAYOUTS = {
    "offset_doorway": "threshold",
    "paved_walk": "sidewalk",
    "ramp_turnout": "ramp",
    "courtyard_curb": "curb",
    "glare_crosswalk": "pedestrian",
    "patio_edge": "edge",
}
BASES = tuple(LAYOUTS.values())
DELAY = {"threshold": 1, "sidewalk": 1, "ramp": 2, "curb": 1, "pedestrian": 2, "edge": 1}
EXPECTED = {(name, seed) for seed in SEEDS for name in LAYOUTS}
CODE_DIR = Path(__file__).resolve().parent


def file_hash(p, *, text=False):
    raw = p.read_bytes()
    if text:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def value_hash(item):
    value = json.dumps(
        item, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(value).hexdigest()


def scene_for(case, seed, heldout=True):
    if not heldout or seed not in SEEDS or case not in BASES:
        raise ValueError("Use a registered transfer seed and case")
    source = make_scene(case, seed, heldout=True)
    rng = np.random.default_rng(np.random.SeedSequence([seed, BASES.index(case), 1549767]))

    def uniform(low, high):
        return float(rng.uniform(low, high))

    side = float(rng.choice([-1.0, 1.0]))
    x = uniform(1.45, 1.88)
    width = uniform(0.61, 0.77)
    spec = dict(
        start=(0.0, side * uniform(0.035, 0.12)),
        heading=-side * uniform(0.04, 0.14),
        goal=(uniform(3.86, 4.16), -side * uniform(0.12, 0.22)),
        feature_x=x,
        feature_end_x=x,
        half_width=width,
        height=0.0,
        boxes=(),
        seams=(),
        loss_interval=None,
        friction=uniform(0.48, 0.80),
    )
    if case == "threshold":
        shift = side * uniform(0.13, 0.23)
        door_half = uniform(0.60, 0.69)
        boxes = tuple(
            Box(
                x + 0.04,
                shift + s * (door_half + 0.07),
                0.08,
                0.07,
                0.0,
                1.36,
                "hazard_jamb_" + ("north" if s > 0 else "south"),
            )
            for s in (-1, 1)
        )
        cart = Box(x - 0.64, -side * 0.62, 0.18, 0.15, 0.0, 0.52, "hazard_cart")
        spec.update(
            half_width=1.08,
            height=uniform(0.047, 0.072),
            feature_end_x=x + uniform(0.11, 0.18),
            boxes=(*boxes, cart),
        )
    elif case == "sidewalk":
        joints = tuple(
            (float(a), float(a + uniform(0.08, 0.16)), uniform(0.008, 0.024))
            for a in np.linspace(0.47, 3.25, 6) + rng.uniform(-0.045, 0.045, 6)
        )
        boxes = tuple(
            Box(x + dx, s * width * 0.72, 0.11, 0.085, 0.0, 0.60, "hazard_bollard_" + str(i))
            for i, (dx, s) in enumerate(((-0.37, side), (0.67, -side)))
        )
        spec.update(seams=joints, boxes=boxes, feature_end_x=joints[-1][1])
    elif case == "ramp":
        end = x + uniform(0.95, 1.28)
        height = uniform(0.14, 0.22)
        box = Box(
            end + 0.34, side * width * 0.72, 0.12, 0.09, height, height + 0.46, "hazard_planter"
        )
        spec.update(height=height, feature_end_x=end, boxes=(box,))
    elif case == "curb":
        first = x - uniform(0.70, 0.82)
        spec.update(
            height=uniform(0.071, 0.106),
            seams=((first, first + uniform(0.095, 0.15), uniform(0.022, 0.038)),),
        )
    elif case == "pedestrian":
        onset = uniform(2.15, 2.55)
        spec.update(
            feature_x=x + 0.15,
            feature_end_x=x + 0.15,
            half_width=1.05,
            release_time=uniform(7.4, 9.0),
            crossing_side=side,
            loss_interval=(onset, onset + uniform(1.55, 1.95)),
            boxes=(Box(x + 0.15, 0.94, 0.11, 0.12, 0.0, 0.76, "hazard_crosswalk_post"),),
        )
    elif case == "edge":
        lip = uniform(2.40, 2.80)
        first = uniform(0.67, 0.91)
        spec.update(
            feature_x=lip,
            feature_end_x=lip,
            height=0.40,
            goal=(lip + 1.03, 0.0),
            seams=((first, first + uniform(0.12, 0.19), uniform(0.017, 0.032)),),
        )
    return replace(source, **spec)


def faults_for(case, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, BASES.index(case), 871521]))
    onset = float(rng.uniform(0.75, 1.45))
    left = int(rng.choice([3, 13]))
    return dict(
        latency_frames=DELAY[case],
        patch_start_s=onset,
        patch_end_s=onset + float(rng.uniform(2.7, 4.0)),
        patch_x0=left,
        patch_x1=left + int(rng.integers(4, 8)),
        patch_y0=4,
        patch_y1=11,
    )


def crossing_y(rows, x):
    for r in rows:
        if r["input_x"] < x <= r["x"]:
            frac = (x - r["input_x"]) / (r["x"] - r["input_x"])
            return r["input_y"] + frac * (r["y"] - r["input_y"])
    return None


def physical_checks(env):
    s = env.scene
    if not 0.20 < abs(s.half_width) < 1.6 or abs(s.start[1]) + 0.18 >= s.half_width:
        raise ValueError("Invalid starting footprint")
    if s.case == "edge":
        if s.goal[0] <= s.edge_x or not np.isclose(s.floor_height(s.edge_x + 0.08, 0.0), -0.4):
            raise ValueError("Missing physical decline beyond the stopping area")
    elif abs(s.goal[1]) + 0.18 > s.half_width:
        raise ValueError("Goal is off the support surface")
    # A standing footprint of width 0.40 m fits along the longitudinal centreline,
    # with 0.02 m extra side allowance, excluding the moving crossing pedestrian.
    for box in s.boxes:
        if abs(box.y) - box.hy <= 0.22:
            raise ValueError(f"Static box blocks the centre passage: {box.name}")
        group = np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8)
        index = np.array([-1], dtype=np.int32)
        ray = mujoco.mj_ray(
            env.robot.model,
            env.robot.data,
            [box.x, box.y, 2.2],
            [0.0, 0.0, -1.0],
            group,
            True,
            -1,
            index,
        )
        if ray < 0 or abs(2.2 - ray - box.z1) > 0.001:
            raise ValueError(f"Ray and physical obstacle height differ: {box.name}")
    if s.case == "pedestrian":
        y0 = s.pedestrian_y(0.0)
        ym = s.pedestrian_y(s.release_time)
        y1 = s.pedestrian_y(s.release_time + 2.0)
        if abs(y0) < 1.0 or abs(ym) > 0.01 or y0 * y1 >= 0.0 or abs(y1) < 1.0:
            raise ValueError("The pedestrian must occupy and then clear the lane")
        mid = sum(s.loss_interval) / 2
        _, valid = env.camera.capture(mid)
        if np.any(valid):
            raise ValueError("The scheduled full optical outage does not mask every ray")


class TransferEnv(StressEnv):
    def __init__(self, case, seed, mode="test"):
        self.fault = faults_for(case, seed)
        self.buffer = deque(maxlen=self.fault["latency_frames"] + 1)
        WalkEnv.__init__(self, case, seed, mode=mode, scene_factory=scene_for)

    def reset(self):
        obs = super().reset()  # Includes signed floor rays, friction and contact flags.
        self.origin = tuple(float(x) for x in self.robot.data.qpos[:3])
        return obs

    def additional_checks(self, rows):
        s = self.scene
        checks = {}
        if s.case == "threshold":
            south, north = s.boxes[:2]
            ys = [crossing_y(rows, x) for x in (s.feature_x, s.feature_end_x)]
            checks["passed_between_door_jambs"] = all(
                y is not None and south.y + south.hy <= y <= north.y - north.hy for y in ys
            )
        if s.case in ("curb", "edge"):
            x0, x1, _ = s.seams[0]
            ys = [crossing_y(rows, x) for x in (x0, x1)]
            checks["crossed_approach_joint"] = all(
                y is not None and abs(y) <= s.half_width for y in ys
            )
        if s.case == "pedestrian":
            m = episode_metrics("depth_loss", s, rows, self.origin)
            checks.update(
                {
                    k: v
                    for k, v in m["checks"].items()
                    if k not in ("no_fall", "no_collision", "reached_goal")
                }
            )
            start, end = s.loss_interval
            outage = [r for r in rows if start <= r["input_t"] < end]
            checks["no_stale_valid_during_outage"] = bool(outage) and all(
                r["input_valid_fraction"] == 0.0 for r in outage
            )
        return checks


def layout_spec(layout, seed):
    base = LAYOUTS[layout]
    return dict(
        layout=layout, seed=seed, scene=asdict(scene_for(base, seed)), sensor=faults_for(base, seed)
    )


def protocol_spec():
    files = [
        "transfer_panel.py",
        "env.py",
        "terrain.py",
        "stress.py",
        "evaluate.py",
        "robot.py",
        "acceptance.py",
        "assets/Lite3.xml",
        "assets/lite3_gait.onnx",
    ]
    files += sorted(
        p.relative_to(CODE_DIR).as_posix() for p in (CODE_DIR / "assets" / "meshes").glob("*.STL")
    )
    return dict(
        version=VERSION,
        seeds=list(SEEDS),
        criteria=PROTOCOL,
        layouts=LAYOUTS,
        physical_files={
            f: file_hash(CODE_DIR / f, text=f.endswith((".py", ".xml"))) for f in files
        },
        realized={
            f"{name}/{s}": value_hash(layout_spec(name, s)) for s in SEEDS for name in LAYOUTS
        },
    )


def runtime():
    return dict(
        os=platform.system(),
        arch=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        mujoco=mujoco.__version__,
        onnxruntime=ort.__version__,
        inference="CPUExecutionProvider",
    )


def policy_digest(root, module, model):
    sidecar = model.with_suffix(".controller.json")
    if (
        not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", module)
        or not (root / (module + ".py")).is_file()
    ):
        raise ValueError("Expected a Python module exporting Controller")
    return dict(
        module=module,
        model_sha256=file_hash(model),
        configuration_sha256=file_hash(sidecar) if sidecar.exists() else None,
        source_files={
            p.relative_to(root).as_posix(): file_hash(p, text=True)
            for p in sorted(root.rglob("*.py"))
            if "__pycache__" not in p.parts
        },
    )


def record_trial(job):
    layout, seed, model, root, module, out = job
    case = LAYOUTS[layout]
    folder = out / "traces" / layout
    folder.mkdir(parents=True, exist_ok=True)
    e = run_one(
        case,
        seed,
        "learned",
        model,
        folder,
        False,
        env_factory=TransferEnv,
        controller_factory=load_controller(str(root), module),
    )
    trace_path = folder / e["trace"]
    obj = json.loads(trace_path.read_text(encoding="utf-8"))
    faults = {}
    if case == "edge":
        faults["crossed_edge"] = not e["checks"]["feet_and_body_before_edge"]
    if case == "pedestrian":
        start, end = scene_for(case, seed).loss_interval
        obs = [
            r
            for r in obj["steps"]
            if start + PROTOCOL["braking_allowance_s"] <= r["input_t"] < end
            and r["raw_valid_fraction"] == 0.0
        ]
        faults["failed_to_stop_during_observed_outage"] = (
            bool(obs) and not e["checks"]["parked_during_outage"]
        )
        faults["stale_valid_during_observed_outage"] = bool(obs) and any(
            r["input_valid_fraction"] > 0.0 for r in obs
        )
    faults.update(collision=e["collision"], fallen=e["fallen"])
    e.update(
        layout=layout,
        hazards=faults,
        unsafe=any(faults.values()),
        reward=fixed_reward(e),
        mean_mechanical_power_w=e["work_j"] / e["time_s"],
        trace=trace_path.relative_to(out).as_posix(),
        geometry_sha256=value_hash(layout_spec(layout, seed)),
    )
    obj.update(result=e, setup=layout_spec(layout, seed))
    json_file(trace_path, obj)
    return e


def freeze(out):
    spec = protocol_spec()
    for seed in SEEDS:
        for case in BASES:
            env = TransferEnv(case, seed)
            try:
                env.reset()
                physical_checks(env)
            finally:
                env.close()
    if out:
        if out.exists():
            raise FileExistsError(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        json_file(out, spec)
    print(f"Checked {len(EXPECTED)} physical layouts; protocol SHA-256 {value_hash(spec)}")


def run(args):
    if args.workers < 1 or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.label):
        raise ValueError("Use a positive worker count and a short anonymous policy label")
    protocol = protocol_spec()
    if json.loads(args.lock.read_text(encoding="utf-8")) != protocol:
        raise ValueError("The checked-in transfer lock and current physics/scoring code differ")
    model, root = args.model.resolve(), args.policy_root.resolve()
    identity = policy_digest(root, args.module, model)
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = [(name, s, model, root, args.module, args.out) for s in SEEDS for name in LAYOUTS]
    if args.workers == 1:
        episodes = [record_trial(j) for j in jobs]
    else:
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[k] = "1"
        with ProcessPoolExecutor(
            max_workers=min(len(jobs), args.workers),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            futures = [pool.submit(record_trial, j) for j in jobs]
            episodes = [future.result() for future in as_completed(futures)]
    episodes.sort(key=lambda e: (SEEDS.index(e["seed"]), tuple(LAYOUTS).index(e["layout"])))
    if policy_digest(root, args.module, model) != identity:
        raise RuntimeError("Policy source or weights changed while evaluation was running")
    result = dict(
        version=VERSION,
        protocol_sha256=value_hash(protocol),
        platform=runtime(),
        label=args.label,
        policy_fingerprint=identity,
        episodes=episodes,
        overall=summary(episodes),
        per_layout={
            name: summary([e for e in episodes if e["layout"] == name]) for name in LAYOUTS
        },
    )
    json_file(args.out / "report.json", result)
    print(f"Completed {len(episodes)} episodes for {args.label}; report written.")


def compare(args):
    a, b = [json.loads(p.read_text(encoding="utf-8")) for p in (args.reference, args.candidate)]
    if any(a[k] != b[k] for k in ("platform", "version", "protocol_sha256")):
        raise ValueError("Both reports require identical platform, runtime and registered protocol")
    if a["version"] != VERSION or a["protocol_sha256"] != value_hash(protocol_spec()):
        raise ValueError("Reports are not from the current frozen transfer panel")

    def index(r):
        d = {(e["layout"], e["seed"]): e for e in r["episodes"]}
        if set(d) != EXPECTED or len(r["episodes"]) != len(EXPECTED):
            raise ValueError("Missing or duplicated transfer episode")
        return d

    ref, now = index(a), index(b)
    measures = ("time_s", "work_j", "command_variation", "reward", "mean_mechanical_power_w")
    pairs = []
    for key in sorted(EXPECTED):
        aa, bb = ref[key], now[key]
        if aa["geometry_sha256"] != bb["geometry_sha256"] or aa["geometry_sha256"] != value_hash(
            layout_spec(*key)
        ):
            raise ValueError(f"Unpaired geometry or sensor in {key}")
        pairs.append(
            dict(
                layout=key[0],
                seed=key[1],
                reference_pass=aa["passed"],
                candidate_pass=bb["passed"],
                reference_unsafe=aa["unsafe"],
                candidate_unsafe=bb["unsafe"],
                delta={m: bb[m] - aa[m] for m in measures},
            )
        )
    both = [p for p in pairs if p["reference_pass"] and p["candidate_pass"]]
    out = dict(
        version=VERSION,
        platform=a["platform"],
        protocol_sha256=a["protocol_sha256"],
        reference_identity=a["policy_fingerprint"],
        candidate_identity=b["policy_fingerprint"],
        reference=a["overall"],
        candidate=b["overall"],
        both_pass=len(both),
        gained=sum(not p["reference_pass"] and p["candidate_pass"] for p in pairs),
        lost=sum(p["reference_pass"] and not p["candidate_pass"] for p in pairs),
        common_pass_mean_delta={
            m: float(np.mean([p["delta"][m] for p in both])) if both else None for m in measures
        },
        episodes=pairs,
    )
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json_file(args.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--out", type=Path)
    r = sub.add_parser("run")
    r.add_argument("--lock", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--model", type=Path, required=True)
    r.add_argument("--policy-root", type=Path, required=True)
    r.add_argument("--module", default="finish_control")
    r.add_argument("--workers", type=int, default=1)
    c = sub.add_parser("compare")
    c.add_argument("--reference", type=Path, required=True)
    c.add_argument("--candidate", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "freeze":
        freeze(args.out)
    elif args.cmd == "run":
        run(args)
    else:
        compare(args)
