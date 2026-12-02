"""Evaluate support commands on the fixed episodes that activated recovery in the previous version."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .brace_control import Controller, SupportSettings
from .evaluate import run_one
from .stress import StressEnv
from .tune_commands import episode_return


def simulate(job):
    value, case, seed, model, family = job
    if family == "setback":
        from .balance_reflex import BalanceSettings, Controller as Balance
        controller = partial(Balance,balance=BalanceSettings(*value))
    else:
        controller = partial(Controller,support=SupportSettings(*value))
    with TemporaryDirectory() as tmp:
        e=run_one(case,seed,"learned",model,Path(tmp),False,env_factory=StressEnv,controller_factory=controller)
    return dict(parameters=value,case=case,seed=seed,passed=e["passed"],fallen=e["fallen"],collision=e["collision"],
                reward=episode_return(e),time_s=e["time_s"],work_j=e["work_j"],variation=e["command_variation"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=["support","setback"],default="support")
    p.add_argument("--grid", type=Path, required=True)
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--system", choices=["linux","windows"],required=True)
    p.add_argument("--model", type=Path, default=Path(__file__).with_name("vision.onnx"))
    p.add_argument("--out", type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    cases=json.loads(args.episodes.read_text(encoding="utf-8"))[args.system]
    grid=json.loads(args.grid.read_text(encoding="utf-8"))
    if args.out.exists():p.error("A new results file is required")
    jobs=[(v,e["case"],e["seed"],args.model,args.family) for v in grid for e in cases]
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("w",encoding="utf-8") as f:
        for row in pool.map(simulate,jobs):
            f.write(json.dumps(row)+"\n")
            f.flush()
    print(f"Finished {len(jobs)} physical episodes",flush=True)


if __name__=="__main__":
    main()

