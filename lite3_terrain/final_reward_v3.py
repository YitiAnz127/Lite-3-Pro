"""Recheck the actually selected navigation implementation on the original 7300k monitoring seeds."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from .evaluate import run_one
from .stress import StressEnv
from .reward_fit import MONITOR
from .tune_commands import episode_return

def one(j):
    root,case,seed=j
    from .acceptance import load_controller
    cls=load_controller(str(root.resolve()),"crossing_release")
    with TemporaryDirectory() as temp:
        r=run_one(case,seed,"learned",root/"vision.onnx",Path(temp),False,env_factory=StressEnv,controller_factory=cls)
    return dict(case=case, seed=seed,passed=r["passed"],fallen=r["fallen"],collision=r["collision"],
                unsafe=r["fallen"] or r["collision"] or not r["checks"].get("feet_and_body_before_edge",True)
                or not r["checks"].get("parked_during_outage",True),reward=episode_return(r))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--policy",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    if a.out.exists():p.error("Use a new output")
    summaries=[];runs=[]
    jobs=[(a.policy,case,seed) for _,case,seed in MONITOR]
    with ProcessPoolExecutor(a.workers) as pool:
        for _ in range(2):
            rows=list(pool.map(one,jobs));runs.append(rows)
            summaries.append(dict(passed=sum(x["passed"] for x in rows),unsafe=sum(x["unsafe"] for x in rows),
                                  mean_reward=sum(x["reward"] for x in rows)/len(rows)))
    a.out.write_text(json.dumps(dict(summaries=summaries,runs=runs),indent=2),encoding="utf-8")
    print(summaries)

