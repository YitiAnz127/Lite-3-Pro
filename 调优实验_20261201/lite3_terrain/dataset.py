"""Sample calibrated depth cameras at varied poses. Privileged geometry labels are training targets only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import mujoco

from .robot import create_model, STAND
from .terrain import CASES, make_scene, DepthCamera

HEADS = ("free", "lift", "drop", "person")


def camera_pose(data, xy, z, angles):
    roll, pitch, yaw = angles
    sr, sp, sy = np.sin(np.array(angles) / 2)
    cr, cp, cy = np.cos(np.array(angles) / 2)
    data.qpos[:3] = (*xy, z)
    data.qpos[3:7] = (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )
    data.qpos[7:19] = STAND


def generate_chunk(task):
    case, seed, count = task
    rng = np.random.default_rng(seed)
    scene = make_scene(case, seed, heldout=False)
    model = create_model(scene)
    data = mujoco.MjData(model)
    camera = DepthCamera(model, data, scene, rng)
    depths, angles, truths = [], [], []
    x0, y0 = scene.start[:2]
    goalx = scene.goal[0]
    for j in range(count):
        x = rng.uniform(x0 - 0.15, goalx - 0.15)
        y = rng.uniform(-0.95, 0.95) + y0
        feat = scene.feature_x
        if feat is not None and np.isfinite(feat) and rng.random() < 0.65:
            x = float(feat) - rng.uniform(0.12, 2.3)
        at_time = rng.uniform(0.0, 12.0)
        person = scene.pedestrian_xy(at_time)
        if person is not None and case == "pedestrian" and rng.random() < 0.70:
            x = person[0] - rng.uniform(0.28, 2.5)
            y = person[1] + rng.uniform(-0.75, 0.75)
        x = float(np.clip(x, x0 - 0.25, goalx + 0.1))
        if case == "edge" and scene.edge_x is not None:
            x = min(x, scene.edge_x - 0.22)
        roll, pitch = np.clip(rng.normal(0, 0.05, 2), -0.15, 0.15)
        yaw = scene.heading + rng.uniform(-0.75, 0.75)
        z = float(scene.floor_height(x, y)) + rng.uniform(0.285, 0.36)
        camera_pose(data, (x, y), z, (roll, pitch, yaw))
        scene.update(model, data, at_time)
        mujoco.mj_forward(model, data)
        depth, valid = camera.capture(at_time)
        # Missing frames have no reliable geometry target. The live controller stops on missing depth.
        if not np.any(valid):
            continue
        truth = scene.truth(x, y, yaw, at_time)
        depths.append(np.where(valid, depth, 0.0).astype(np.float16))
        angles.append((roll, pitch))
        truths.append(np.stack([truth[h] for h in HEADS]))
    return (
        case,
        seed,
        np.stack(depths),
        np.asarray(angles, np.float32),
        np.asarray(truths, np.float32),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layouts", type=int, default=28)
    parser.add_argument("--poses", type=int, default=192)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists")
    args.out.mkdir(parents=True)
    manifest = {}
    for split, base, n in (
        ("train", 3100, args.layouts),
        ("val", 112000, max(4, args.layouts // 5)),
    ):
        tasks = [
            (case, base + i * 911 + j, args.poses) for i, case in enumerate(CASES) for j in range(n)
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            chunks = list(pool.map(generate_chunk, tasks))
        arrays = [np.concatenate([c[k] for c in chunks]) for k in (2, 3, 4)]
        np.savez_compressed(
            args.out / f"{split}.npz", depth=arrays[0], angles=arrays[1], target=arrays[2]
        )
        manifest[split] = [{"case": c[0], "layout_seed": c[1], "frames": len(c[2])} for c in chunks]
        print(split, len(chunks), len(arrays[0]), flush=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
