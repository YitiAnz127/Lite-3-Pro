"""Run the learned Lite3 controller in an indoor or outdoor MuJoCo scene."""

import argparse
import time

from .env import WalkEnv
from .policy import DEFAULT_MODEL
from .runtime_policy import load_policy
from .terrain import CASES


def main():
    p = argparse.ArgumentParser(description="Lite3 自主行走仿真")
    p.add_argument("--case", choices=CASES, default="sidewalk")
    p.add_argument("--seed", type=int, default=186701)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--headless", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--transfer", action="store_true", help="运行带交错障碍的首组迁移场景，须指定登记的种子")
    group.add_argument("--stress", action="store_true", help="运行带视野遮挡和相机延迟的压力场景")
    args = p.parse_args()
    if args.transfer:
        from .transfer_panel import BASES, SEEDS, TransferEnv
        if args.case not in BASES or args.seed not in SEEDS:
            p.error(f"迁移场景 {BASES}，可用种子 {SEEDS}")
        env = TransferEnv(args.case, args.seed)
    elif args.stress:
        from .stress import STRESS_CASES, StressEnv
        if args.case not in STRESS_CASES:
            p.error("可用压力场景：" + ", ".join(STRESS_CASES))
        env = StressEnv(args.case, args.seed)
    else:
        env = WalkEnv(args.case, args.seed)
    controller = load_policy(args.model)
    viewer = None
    info = None
    try:
        obs = env.reset()
        if not args.headless:
            import mujoco.viewer

            viewer = mujoco.viewer.launch_passive(env.robot.model, env.robot.data)
            viewer.opt.geomgroup[5] = 1
            viewer.cam.distance = 2.5
            viewer.cam.azimuth = 128
            viewer.cam.elevation = -26
        old_reason = None
        while obs["t"] < 40 and (viewer is None or viewer.is_running()):
            start = time.monotonic()
            action = controller.act(obs)
            obs, info = env.step(action)
            if controller.last_reason != old_reason:
                old_reason = controller.last_reason
                print(
                    f"{info['t']:.1f}s {old_reason}  vx={action[0]:.2f} wz={action[1]:.2f} lift={action[2]:.3f}",
                    flush=True,
                )
            if viewer:
                with viewer.lock():
                    viewer.cam.lookat[:] = env.robot.data.qpos[:3]
                viewer.sync()
                time.sleep(max(0.0, env.dt - (time.monotonic() - start)))
            if info["fallen"] or info["collision"] or info["reached"]:
                break
        if info is not None:
            print({k: info[k] for k in ("t", "x", "y", "reached", "collision", "fallen")})
    finally:
        if viewer:
            viewer.close()
        env.close()


if __name__ == "__main__":
    main()
