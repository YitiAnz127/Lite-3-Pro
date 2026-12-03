"""Replay historical failure mechanisms on new layouts, with real camera delivery latency."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path

import numpy as np

from .expanded_data_v3 import appearance, disturb, layout_v3, teacher_factory
from .expanded_data import check_stages, norm_arrays, targets
from .terrain import CASES
from .env import WalkEnv


FOCUS = ("curb","threshold","ramp","pedestrian","depth_loss")
SPLITS = ("train","val","test")
REFERENCES = {
    "friction_load_randomization":"https://github.com/leggedrobotics/legged_gym",
    "perception_degradation":"https://leggedrobotics.github.io/rl-perceptiveloco/",
    "data_origin":"All samples generated in the present Lite3 MuJoCo simulation."
}


def delayed_rollout(task):
    case,idx,seed,split,teacher=task
    r=np.random.default_rng(seed)
    variant=1+idx%4
    scene=layout_v3(case,seed,variant,heldout=split=="test")
    if case=="curb":
        scene.height=.100 if idx%4==0 else float(r.uniform(.091,.109))
        scene.friction=.454 if idx%4==0 else float(r.uniform(.426,.482))
    if case=="ramp":
        scene.height=float(r.uniform(.18,.265))
        scene.feature_end_x=scene.feature_x+r.uniform(.80,1.10)
    env=WalkEnv(case,seed,mode="development",scene_factory=lambda *a,**kw: scene)
    ctrl=teacher_factory(teacher)(Path(teacher)/"vision.onnx")
    lag=1+idx%3
    buf=deque(maxlen=lag+1)
    rows=[];control_ts=[];control_steps=[]
    reason="time_limit";reasons=Counter();unusable=0;outage_stops=0
    cfg=appearance(seed)
    try:
        obs=env.reset();check_stages(scene,env.robot.model,env.robot.data);step=0
        while obs["t"]<28.:
            t=float(obs["t"])
            native=np.asarray(obs["depth"])
            image,aug=disturb(native,step,r,cfg)
            if not np.any(image):
                buf.clear()
            else:
                clean,_=env.camera.capture(t,corrupt=False)
                x,y=env.robot.data.xpos[env.body,:2]
                rot=env.robot.data.xmat[env.body].reshape(3,3);yaw=float(np.arctan2(rot[1,0],rot[0,0]))
                buf.append((image,clean,(float(obs["roll"]),float(obs["pitch"])),targets(scene,x,y,yaw,t),
                            step,t,(float(x),float(y),yaw),aug))
            if len(buf)==buf.maxlen:
                source=buf[0]; seen=dict(obs,depth=source[0],valid=source[0]>0,depth_source_t=source[5])
                rows.append(source);control_ts.append(t);control_steps.append(step)
            else:
                zero=np.zeros_like(image)
                seen=dict(obs,depth=zero,valid=zero.astype(bool),depth_source_t=t)
                unusable+=1
            action=ctrl.act(seen);reasons[ctrl.last_reason]+=1
            if not native.any() and action[0]==action[1]==0:
                outage_stops+=1
            obs,info=env.step(action);step+=1
            if info["fallen"] or info["collision"] or info["reached"]:
                reason="fallen" if info["fallen"] else ("collision" if info["collision"] else "reached")
                break
    finally:
        env.close()
    if not rows:
        raise ValueError("No delivered camera frames")
    cap=140 if split=="train" else 110
    take=np.linspace(0,len(rows)-1,min(cap,len(rows)),dtype=int)
    arrays=norm_arrays([rows[i] for i in take],case,seed,variant)
    arrays["control_time_s"]=np.asarray(control_ts,np.float32)[take]
    arrays["control_step"]=np.asarray(control_steps,np.uint16)[take]
    arrays["age_s"]=arrays["control_time_s"]-arrays["time_s"]
    assert np.allclose(arrays["age_s"],lag*.108,atol=1e-4)
    return arrays,dict(case=case,seed=seed,variant=variant,frames=len(take),layout=asdict(scene),
                       latency_steps=lag,invalid_delivery_steps=unusable,stops_on_native_full_loss=outage_stops,
                       action_reasons=dict(reasons),attempted_states=step,termination=reason)


def collect_latency(out,teacher,workers):
    out=out/"latency";out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for split_num,split in enumerate(SPLITS):
            if (out/(split+".npz")).exists():raise FileExistsError(out/(split+".npz"))
            tasks=[(case,j,38_000_000+split_num*300_000+i*1000+j,split,teacher)
                   for i,case in enumerate(FOCUS) for j in range(8 if split=="train" else 3)]
            chunks=list(pool.map(delayed_rollout,tasks))
            data={k:np.concatenate([v[k] for v,_ in chunks]) for k in chunks[0][0]}
            final=out/(split+".npz");tmp=final.with_suffix(".part")
            with tmp.open("wb") as f:np.savez_compressed(f,**data)
            meta=dict(kind="latency",split=split,layouts=len(tasks),frames=len(data["step"]),cases=CASES,
                      field_semantics="step,time_s,depth,clean_depth,angles,target,pose are capture-time; control_step,control_time_s,age_s record actual later delivery to policy",
                      queue="1-3 control steps. Clear old depth immediately on full outage; wait for a fresh queue on recovery.",
                      references=REFERENCES,records=[record for _,record in chunks])
            (out/(split+".json")).write_text(json.dumps(meta,ensure_ascii=False),encoding="utf-8")
            os.replace(tmp,final);print(final,meta["frames"],len(tasks),flush=True)


def audit(out):
    report=dict(definitions=dict(
        curb_band="0.09 <= height <= 0.11 m AND 0.424 <= friction <= 0.484, only primary curb scenes",
        failure_window="14 decision steps including the final pre-fall/pre-collision step (~1.51 s); excludes timeouts and deliberate edge stops",
        timeout_window="Separate last 14 decision steps of time-limited runs",
        near_curb="capture-time trunk x in [riser_x-1.25, riser_x+0.45]",
        near_ramp_crest="capture-time trunk x within 0.60 m of the primary ramp end",
        difficult_ramp="Primary rise >=0.18m and grade (rise/run) >=0.18",
        double_threshold="Primary threshold with at least one further geometric seam",
        visible_degradation="Observed frame has aug_kind>0. Native noise is still present when aug_kind=0.",
        feature_tags="bitmask: bit 0 curb_band, bit 1 near_curb in band, bit 2 near_ramp_crest, bit 3 double_threshold, bit 4 physical_failure_window, bit 5 timeout_window, bit 6 latency"),
        sources=REFERENCES,splits={})
    allseeds=set()
    for split in SPLITS:
        for kind in ("static","rollout","latency"):
            folder=out/kind
            m=json.loads((folder/(split+".json")).read_text(encoding="utf-8"))
            with np.load(folder/(split+".npz")) as f:
                n=len(f["step"]);seeds=f["layout_seed"];steps=f["control_step"] if "control_step" in f else f["step"]
                x=f["pose_xyyaw"][:,0];a=f["aug_kind"];tags=np.zeros(n,np.uint8);by_case={}
                if set(seeds)&allseeds:raise ValueError("Non-disjoint layout IDs")
                allseeds.update(seeds)
                index={}
                for i,v in enumerate(seeds):index.setdefault(int(v),[]).append(i)
                variants=Counter()
                for r in m["records"]:
                    seed=r["seed"];ii=np.asarray(index[seed]);sc=r["layout"];case=r["case"]
                    variants[r["variant"]]+=1
                    bucket=by_case.setdefault(case,Counter())
                    bucket["layouts"]+=1;bucket["frames"]+=len(ii);bucket["augmented"]+=int(np.count_nonzero(a[ii]))
                    if sc.get("stages"):
                        bucket["multistage_layouts"]+=1
                    if case=="curb" and .09<=sc["height"]<=.11 and .424<=sc["friction"]<=.484:
                        tags[ii]|=1;near=ii[(x[ii]>=sc["feature_x"]-1.25)&(x[ii]<=sc["feature_x"]+.45)]
                        tags[near]|=2;bucket["curb_band_layouts"]+=1;bucket["curb_band_frames"]+=len(ii);bucket["curb_band_near_frames"]+=len(near)
                    if case=="ramp":
                        near=ii[abs(x[ii]-sc["feature_end_x"])<=.60];tags[near]|=4
                        bucket["near_crest_frames"]+=len(near)
                        if sc["height"]>=.18 and sc["height"]/(sc["feature_end_x"]-sc["feature_x"])>=.18:
                            bucket["difficult_ramp_layouts"]+=1;bucket["difficult_near_crest_frames"]+=len(near)
                    if case=="threshold" and sc["seams"]:
                        tags[ii]|=8;bucket["double_threshold_layouts"]+=1;bucket["double_threshold_frames"]+=len(ii)
                    reason=r["termination"];bucket["terminal_"+reason]+=1
                    if reason in ("fallen","collision","time_limit"):
                        near=ii[steps[ii]>=r["attempted_states"]-14]
                        tags[near]|=32 if reason=="time_limit" else 16
                        bucket["timeout_window_frames" if reason=="time_limit" else "failure_window_frames"]+=len(near)
                    if kind=="latency":
                        tags[ii]|=64;bucket["delayed_frames"]+=len(ii)
                tagname=f"{split}_sampling_flags.npz"
                np.savez_compressed(folder/tagname,feature_tags=tags)
                record=dict(layouts=len(index),frames=n,variant_layout_counts=dict(variants),per_case=by_case,
                            sampling_file=tagname,visible_degradation_frames=int(np.count_nonzero(a)))
                if "age_s" in f:
                    age=f["age_s"];record["actual_latency_frames_by_age_s"]={str(v):int(np.isclose(age,v,atol=1e-4).sum()) for v in (.108,.216,.324)}
                report["splits"][f"{kind}/{split}"]=record
    report["unique_layouts_all"]=len(allseeds)
    (out/"failure_coverage.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("v3_data"))
    p.add_argument("--teacher-package",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--workers",type=int,default=8);p.add_argument("--audit-only",action="store_true")
    args=p.parse_args()
    if not 1<=args.workers<=8:p.error("Use 1-8 workers")
    if not args.audit_only:collect_latency(args.out,str(args.teacher_package.resolve()),args.workers)
    audit(args.out)


if __name__=="__main__":
    main()
