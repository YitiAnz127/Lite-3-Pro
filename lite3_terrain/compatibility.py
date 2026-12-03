"""Calibrate corrections on already known regression layouts. The transfer lock is never read."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import partial
import json
from tempfile import TemporaryDirectory

from .scaled_temporal import Controller
from .env import WalkEnv
from .stress import StressEnv
from .evaluate import run_one
from .tune_commands import episode_return

# Each field is tied to an observed failure mode in earlier releases: thin risers, slip, false edges, late yielding.
KNOWN = [("R","pedestrian",291073),("R","threshold",186701),("R","ramp",437719),
         ("S","curb",9100067),("S","curb",751027),("S","curb",9100031),
         ("S","threshold",751027),("S","threshold",751063),("S","threshold",9100007),
         ("S","threshold",9100067),("S","ramp",751001),("S","ramp",751027),
         ("S","edge",9100067),("S","pedestrian",751027),("S","depth_loss",9100099)]

# Only new lower-risk or conservative semantic corrections can enter the regression shortlist.
# The full network is already compared separately on all 74 episodes.
CONFIGS={
    "all_moderate":(.65,.18, [1,1,1,1],0.),
    "all_temporal":(.40,.26, [1,1,1,1],.50),
    "semantic":(.80,.12, [0,0,1,1],0.),
    "semantic_temporal":(.80,.12, [0,0,1,1],.65),
    "raised_and_risk":(.72,.22,[0,1,1,1],.65),
    "clearance_and_risk":(.68,.22,[1,0,1,1],.65),
    "risk_consensus":(.52,.30,[0,0,1,1],.75),
    "risk_consensus_plain":(.52,.30,[0,0,1,1],0.)
}

def one(job):
    name,kind,case,seed,path=job
    w,m,h,a=CONFIGS[name]
    factory=partial(Controller,alpha=a,fusion=dict(weight=w,margin=m,heads=h,reference="reference.onnx"))
    with TemporaryDirectory() as tmp:
        e=run_one(case,seed,"learned",path,Path(tmp),False,env_factory=WalkEnv if kind=="R" else StressEnv,
                  controller_factory=factory)
    return dict(candidate=name,split=kind,case=case,seed=seed,passed=e["passed"],fallen=e["fallen"],
                collision=e["collision"],unsafe=e["fallen"] or e["collision"] or not e["checks"].get("feet_and_body_before_edge",True)
                or not e["checks"].get("parked_during_outage",True),reward=episode_return(e),elapsed_s=e["time_s"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=6); a=p.parse_args()
    if a.out.exists():p.error("Use a fresh output")
    jobs=[(name,*entry,a.model) for name in CONFIGS for entry in KNOWN]
    with ProcessPoolExecutor(a.workers) as pool,a.out.open("w",encoding="utf-8") as f:
        for r in pool.map(one,jobs):f.write(json.dumps(r)+"\n");f.flush()
    print(len(jobs),"fixed regression calibrations")
if __name__=="__main__":main()

