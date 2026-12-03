"""Measure the selected controller (including the actual correction paths) on fixed reward panels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from .scale_reward import physical_episode, CONFIRM, MONITOR


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--model",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path);p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if a.out.exists():p.error("Use a fresh result file")
    cfg=json.loads(a.model.with_suffix(".controller.json").read_text(encoding="utf-8"))
    f=cfg["fusion"];v=(f["weight"],f["margin"],cfg.get("temporal_alpha",0.))
    heads=f["heads"]
    jobs=[];panels=[]
    for panel_name,cases in [("confirmation",CONFIRM),("monitor",MONITOR),("retest",MONITOR)]:
        for model_name,params,prior in (("old",(0.,0.,0.),True),("candidate",v,False)):
            if panel_name=="retest" and prior:continue
            for e in cases:
                jobs.append((model_name,params,prior,heads,e,"scaled_temporal",a.model.resolve()))
                panels.append(panel_name)
    with ProcessPoolExecutor(a.workers) as pool:rows=list(pool.map(physical_episode,jobs))
    summary={}
    for panel in set(panels):
        summary[panel]={}
        for name in ("old","candidate"):
            es=[r for r,l in zip(rows,panels) if l==panel and r["candidate"]==name]
            if not es:continue
            summary[panel][name]=dict(n=len(es),passed=sum(r["passed"] for r in es),unsafe=sum(r["unsafe"] for r in es),
                  mean_reward=float(np.mean([r["reward"] for r in es])),temporal_steps=sum(r["temporal_intervention_steps"] for r in es))
    a.out.write_text(json.dumps({"summary":summary,"panels":panels,"episodes":rows},indent=2))
    print(summary)
if __name__=="__main__":main()

