"""Development comparison. All policies face the identical same-seed physics and camera disturbances."""
import argparse
import json
import os
from pathlib import Path
from functools import partial
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
from .evaluate import run_one
from .env import WalkEnv
from .finish_control import Controller as Finish
from .scale_control import Controller as Scaled
from .stress import StressEnv, STRESS_CASES
from .tune_commands import episode_return

FUSIONS={"old":None,"raw":{"weight":1.,"margin":0.},"soft":{"weight":.65,"margin":.10},
         "conservative":{"weight":.5,"margin":.26},"risk":{"weight":.9,"margin":.12,"heads":[0,0,1,1]}}

def worker(job):
    label,path,variant,stress,case,seed=job
    fusion=FUSIONS[variant]
    factory=Finish if fusion is None else partial(Scaled,fusion=fusion)
    with TemporaryDirectory() as tmp:
        e=run_one(case,seed,"learned",path,Path(tmp),False,env_factory=StressEnv if stress else WalkEnv,
                  controller_factory=factory)
    return dict(label=label,variant=variant,case=case,seed=seed,stress=stress,
                reward=episode_return(e),**{k:e[k] for k in ("checks","passed","fallen","collision","time_s","work_j","goal_progress_m")})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True);p.add_argument("--label",required=True)
    p.add_argument("--variants",nargs="+",default=["raw"],choices=FUSIONS)
    p.add_argument("--out",required=True,type=Path);p.add_argument("--workers",default=8,type=int)
    a=p.parse_args()
    if a.out.exists():p.error("Fresh file required")
    for k in ("TF_NUM_INTRAOP_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
    panel=[(True,c,seed) for seed in (41011003,41011047) for c in STRESS_CASES]+[(False,c,41011081) for c in ("indoor","sidewalk")]
    jobs=[(a.label,a.model,v,*entry) for v in a.variants for entry in panel]
    with ProcessPoolExecutor(a.workers) as pool: rows=list(pool.map(worker,jobs))
    a.out.write_text(json.dumps(rows,indent=2),encoding="utf-8")
    for v in a.variants:
        es=[r for r in rows if r["variant"]==v]
        print(v,sum(r["passed"] for r in es),len(es),sum(r["fallen"] or r["collision"] for r in es),
              sum(r["reward"] for r in es)/len(es))
if __name__=="__main__":main()

