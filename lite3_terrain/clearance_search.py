"""Post-outage timing calibration on the previously disclosed 4900 panel."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json
from tempfile import TemporaryDirectory
from .reacquire import Controller
from .evaluate import run_one
from .transfer_panel import TransferEnv,SEEDS

def one(j):
    model,seed,wait=j
    with TemporaryDirectory() as tmp:
        r=run_one('pedestrian',seed,'learned',model,Path(tmp),False,env_factory=TransferEnv,
                  controller_factory=partial(Controller,clear_time=wait))
    return dict(clear_time=wait,seed=seed,passed=r["passed"],collision=r["collision"],fallen=r["fallen"],
                progress=r["goal_progress_m"],time_s=r["time_s"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error("Use a new output")
    with ProcessPoolExecutor(6) as ex:
        rs=list(ex.map(one,[(a.model,s,d) for d in (.43,.65,.87,1.08,1.30) for s in SEEDS]))
    a.out.write_text(json.dumps(rs,indent=2),encoding="utf-8")
    for d in (.43,.65,.87,1.08,1.30):
        group=[q for q in rs if q["clear_time"]==d]
        print(d,sum(q["passed"] for q in group),sum(q["collision"] or q["fallen"] for q in group))

