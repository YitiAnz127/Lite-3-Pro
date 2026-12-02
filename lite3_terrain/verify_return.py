"""Re-evaluate selected generations using the final controller and unchanged reward monitor."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from .acceptance import load_controller
from .evaluate import run_one
from .policy import CommandSettings
from .reward_fit import MONITOR, plateau
from .stress import StressEnv
from .tune_commands import episode_return

def one(task):
    gen,settings,case,seed,model=task
    from .recovery_control import Controller
    factory=partial(Controller,settings=CommandSettings(**settings),stability=1.)
    with TemporaryDirectory() as td:
        e=run_one(case,seed,"learned",model,Path(td),False,env_factory=StressEnv,controller_factory=factory)
    unsafe=e["collision"] or e["fallen"] or not e["checks"].get("feet_and_body_before_edge",True) or not e["checks"].get("parked_during_outage",True)
    return dict(generation=gen,case=case,seed=seed,reward=episode_return(e),passed=e["passed"],unsafe=unsafe)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True);p.add_argument("--generations",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    if args.out.exists():p.error("fresh output required")
    history=[json.loads(l) for l in args.generations.read_text().splitlines()]
    configs=[(str(r["generation"]),r["chosen"]) for r in history]+[("repeat",history[-1]["chosen"])]
    jobs=[(gen,settings,case,seed,args.model) for gen,settings in configs for _,case,seed in MONITOR]
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
    with ProcessPoolExecutor(args.workers) as pool:rows=list(pool.map(one,jobs))
    curves=[]
    for gen,_ in configs:
        es=[e for e in rows if e["generation"]==gen]
        curves.append(dict(generation=gen,n=len(es),mean_reward=sum(e["reward"] for e in es)/len(es),
                           passed=sum(e["passed"] for e in es),unsafe=sum(e["unsafe"] for e in es)))
    rule=plateau(curves[:-1]); repeat=plateau(curves[:-2]+curves[-1:])
    args.out.write_text(json.dumps(dict(curve=curves,plateau=rule,retest=repeat,episodes=rows),indent=2),encoding="utf-8")
    print(curves,rule)
if __name__=="__main__":main()

