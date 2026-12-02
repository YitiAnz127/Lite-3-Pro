"""Closed-loop development diagnostics for perception checkpoints on identical courses."""
import argparse
import json
import os
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from .evaluate import run_one
from .stress import STRESS_CASES, StressEnv
from .tune_commands import episode_return

def run(task):
    label,path,kind,seed,case=task
    factory=None
    if kind=="stable":
        from .stable_control import StableController
        factory=StableController
    with TemporaryDirectory() as tmp:
        e=run_one(case,seed,"learned",path,Path(tmp),False,env_factory=StressEnv,controller_factory=factory)
    return dict(label=label,kind=kind,seed=seed,case=case,reward=episode_return(e),
                **{k:e[k] for k in ("passed","fallen","collision","checks","time_s","work_j","goal_progress_m")})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,nargs="+",required=True)
    p.add_argument("--labels",nargs="+",required=True)
    p.add_argument("--kinds",nargs="+",default=["origin"],choices=["origin","stable"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    if len(args.models)!=len(args.labels) or args.out.exists():p.error("labels/paths must match and output must be new")
    jobs=[(label,path,kind,seed,case) for label,path in zip(args.labels,args.models)
          for kind in args.kinds for seed in (7121301,7121337) for case in STRESS_CASES]
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
    with ProcessPoolExecutor(args.workers) as pool: rows=list(pool.map(run,jobs))
    args.out.write_text(json.dumps(rows,indent=2),encoding="utf-8")
    for label in args.labels:
        for kind in args.kinds:
            es=[r for r in rows if (r["label"],r["kind"])==(label,kind)]
            print(label,kind,sum(e["passed"] for e in es),len(es),sum(e["fallen"] for e in es),sum(e["reward"] for e in es)/len(es))
if __name__=="__main__":main()

