"""Evaluate incumbent, raw student and actual chosen mixture on identical held-out frames."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from .scale_control import CorrectionSession
from .perception_audit import frame_metrics, summarise, read_data


def predictions(session, data):
    scores=[]; risks=[]; misses=[]
    for i in range(0,len(data["depth"]),256):
        idx=slice(i,i+256)
        a=data["angles"][idx].astype(np.float32)
        x=data["depth"][idx].astype(np.float32)
        c=data["clean_depth"][idx].astype(np.float32)
        def infer(d):
            return session.run(None,{"depth":d,"angles":a})[0]
        s,r,m=frame_metrics(x,data["target"][idx],infer(x),infer(c))
        scores.append(s);risks.append(r);misses.append(m)
    return tuple(np.concatenate(ls) for ls in (scores,risks,misses))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--split",choices=["val","test"],default="test")
    args=p.parse_args()
    if args.out.exists():p.error("Use a fresh output")
    cfg=json.loads(args.model.with_suffix(".controller.json").read_text(encoding="utf-8"))["fusion"]
    ref=args.model.parent/cfg["reference"]
    so=ort.SessionOptions();so.intra_op_num_threads=so.inter_op_num_threads=1
    raw=ort.InferenceSession(str(args.model),so,providers=["CPUExecutionProvider"])
    inc=ort.InferenceSession(str(ref),so,providers=["CPUExecutionProvider"])
    fused=CorrectionSession(raw,ref,cfg["weight"],cfg["margin"],cfg["heads"])
    report={}
    for kind in ("static","rollout","latency"):
        path=args.root/kind/(args.split+".npz")
        data=read_data(path);n=len(data["depth"])
        with np.load(args.root/kind/(args.split+"_sampling_flags.npz")) as f:
            flags=f["feature_tags"]
        masks={"all":np.arange(n),"difficult_curb":np.flatnonzero(flags&2),"ramp_top":np.flatnonzero(flags&4),
               "double_threshold":np.flatnonzero(flags&8),"before_contact_or_fall":np.flatnonzero(flags&16)}
        report[kind]=dict(frames=n,layouts=len(np.unique(data["layout_seed"])),metrics={})
        for name,model in (("published",inc),("raw",raw),("actual_fusion",fused)):
            s,r,m=predictions(model,data)
            report[kind]["metrics"][name]={k:summarise(s,r,m,ids) for k,ids in masks.items()}
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print({k:{m:round(x["all"]["loss"],5) for m,x in v["metrics"].items()} for k,v in report.items()})
if __name__=="__main__":main()

