"""Tune one global command setting on the user's fixed courses. Scores are in-panel calibration."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import partial
import argparse
from dataclasses import asdict
import json
import os

from .policy import CommandSettings
from .stable_control import StableController
from .evaluate import run_one
from .env import WalkEnv
from .stress import StressEnv
from .tune_commands import episode_return

TASKS=(("regular","pedestrian",291073),("stress","threshold",751027),("stress","threshold",751063),
       ("stress","ramp",751001),("stress","curb",751027),("stress","threshold",9100007),
       ("stress","curb",9100067),("regular","indoor",31091),("stress","edge",751001),
       ("stress","depth_loss",751001),("stress","ramp",9100031),("stress","curb",751063))
# Retain the fixed regular evaluation seeds as well as the fixed stress seeds.
TASKS=tuple((s,c,186701 if i==31091 else i) for s,c,i in TASKS)
# person threshold, swing height scale, traversing speed, cruise speed, stability gain
BASE = [
    (.380828,1.063199,.324523,.372685,1.0),
    (.30,1.0,.32,.39,1.0),
    (.30,.82,.28,.36,.85),
    (.30,.84,.345,.405,.85),
    (.30,.94,.35,.41,1.0),
    (.30,.94,.28,.34,1.0),
    (.30,1.10,.32,.39,.7),
    (.30,.85,.32,.36,.55),
    (.30,1.16,.31,.36,.4),
    (.30,.76,.35,.425,1.0),
]

def one(task):
    idx,values,case,seed,stress,path=task
    settings=CommandSettings(*values[:4])
    candidate=partial(StableController,settings=settings,stability=values[4])
    with TemporaryDirectory() as td:
        e=run_one(case,seed,"learned",path,Path(td),False,env_factory=StressEnv if stress else WalkEnv,controller_factory=candidate)
    return dict(id=idx,values=values,case=case,seed=seed,passed=e["passed"],fallen=e["fallen"],collision=e["collision"],
                unsafe=e["fallen"] or e["collision"] or not e["checks"].get("feet_and_body_before_edge",True),
                reward=episode_return(e),t=e["time_s"],progress=e["goal_progress_m"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,type=Path);p.add_argument("--out",required=True,type=Path);p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    if args.out.exists():p.error("New output path required")
    jobs=[(i,values,case,seed,suite=="stress",args.model) for i,values in enumerate(BASE) for suite,case,seed in TASKS]
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[key]="1"
    with ProcessPoolExecutor(args.workers) as pool,args.out.open('w') as f:
        for r in pool.map(one,jobs):f.write(json.dumps(r)+"\n");f.flush()
if __name__=="__main__":main()

