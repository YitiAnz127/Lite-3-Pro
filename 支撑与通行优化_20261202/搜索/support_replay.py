"""Record commands, measured body attitude, and the camera view for one physical comparison."""
import argparse
import csv
from pathlib import Path

import numpy as np
from .evaluate import EpisodeVideo
from .stress import StressEnv
from .env import WalkEnv
from .acceptance import load_controller


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--module", required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--case", default="curb")
    p.add_argument("--seed", type=int, default=9100067)
    p.add_argument("--regular", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--video", action="store_true")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    controller=load_controller(str(args.root.resolve()),args.module)(args.model.resolve(), mode="learned")
    env=(WalkEnv if args.regular else StressEnv)(args.case,args.seed)
    video=None
    try:
        obs=env.reset()
        if args.video:
            video=EpisodeVideo(args.out/"replay.mp4",env.robot,env.scene,args.case,"learned")
        with (args.out/"telemetry.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f)
            writer.writerow(("t_in","t_out","x_in","x_out","roll_in_deg","pitch_in_deg","roll_out_deg","pitch_out_deg",
                             "vx_cmd","yaw_cmd","lift_cmd","action","work_j","fallen","collision","goal"))
            while obs["t"] < 40:
                xyz=tuple(env.robot.data.qpos[:3])
                action=controller.act(obs)
                if video:video.append(obs,xyz,action,env.dt)
                out,info=env.step(action)
                writer.writerow((obs["t"],out["t"],xyz[0],info["x"],*np.degrees([obs["roll"],obs["pitch"],out["roll"],out["pitch"]]),
                                 *action,controller.last_reason,info["work_j"],info["fallen"],info["collision"],info["reached"]))
                obs=out
                if info["fallen"] or info["collision"] or info["reached"]:break
        print({k:info[k] for k in ("t","reached","fallen","collision")})
    finally:
        if video:video.close()
        env.close()
if __name__=="__main__":main()

