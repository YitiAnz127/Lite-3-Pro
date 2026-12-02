"""Score baseline, vision-only and stabilized controllers on the same return monitor."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from .reward_fit import MONITOR, episode
from .policy import CommandSettings
from dataclasses import asdict


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published",type=Path,required=True)
    parser.add_argument("--previous",type=Path,required=True)
    parser.add_argument("--new",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    if args.out.exists():parser.error("Output must be new")
    groups=[("published",args.published,"original"),("previous",args.previous,"original"),
            ("vision_only",args.new,"original"),("stable_initial",args.new,"stable")]
    jobs=[]
    for name,path,style in groups:
        settings=tuple(asdict(CommandSettings.for_model(path)).values())
        jobs.extend((name,settings,entry,str(path),style,1.) for entry in MONITOR)
    with ProcessPoolExecutor(args.workers) as pool: rows=list(pool.map(episode,jobs))
    summary={}
    for group in groups:
        name=group[0]
        subset=[row for row in rows if row["candidate"]==name]
        summary[name]=dict(mean_reward=float(np.mean([e["reward"] for e in subset])),
                           passed=sum(e["passed"] for e in subset),unsafe=sum(e["unsafe"] for e in subset),n=len(subset))
    args.out.write_text(json.dumps(dict(summary=summary,episodes=rows),indent=2),encoding="utf-8")
    print(summary,flush=True)

if __name__=="__main__":main()

