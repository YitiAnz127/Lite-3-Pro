"""Expanded, layout-disjoint perception data from transformed MuJoCo terrain and frozen policy rollouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
import hashlib
import json
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .dataset import camera_pose, HEADS
from .env import WalkEnv
from .robot import create_model
from .rollout_data import corrupt, frozen_modules
from .stress import make_stress_scene, STRESS_CASES
from .terrain import CASES, Scene, DepthCamera, Box, make_scene


@dataclass
class ExpandedScene(Scene):
    # Each added solid has an ascending face, a level tread and a descending face.
    # Repeated x coordinates denote a vertical riser.
    stages: tuple
    payload_kg: float
    payload_xy: tuple
    mount: tuple

    def floor_height(self, x, y):
        x, y = np.broadcast_arrays(x, y)
        inside = abs(y) <= self.half_width
        h = super().floor_height(x, y)
        if self.case in ("threshold","indoor","pedestrian"):
            h = np.where(inside,h,0.)
        for a,b,c,d,rise in self.stages:
            f = np.ones_like(x,dtype=float)
            if b>a:
                f = np.minimum(f,(x-a)/(b-a))
            if d>c:
                f = np.minimum(f,(d-x)/(d-c))
            h = h + np.where(inside & (x>=a) & (x<=d),rise*np.clip(f,0,1),0.)
        return float(h) if np.ndim(h)==0 else h

    def install(self, root):
        super().install(root)
        root = root.getroot() if isinstance(root,ET.ElementTree) else root
        world = root.find("worldbody")
        for i,(a,b,c,d,h) in enumerate(self.stages):
            base = super().floor_height((a+d)/2,0.)
            for j,(start,end,lo,hi) in enumerate(((a,b,0,h),(b,c,h,h),(c,d,h,0))):
                if end <= start:
                    continue
                angle = np.arctan2(hi-lo,end-start)
                thick = .018
                xyz = ((start+end)/2+thick*np.sin(angle),0.,base+(lo+hi)/2-thick*np.cos(angle))
                ET.SubElement(world,"geom",name=f"terrain_series_{i}_{j}",type="box",
                              pos=" ".join(map(str,xyz)),
                              size=f"{np.hypot(end-start,hi-lo)/2} {self.half_width} {thick}",
                              quat=f"{np.cos(angle/2)} 0 {-np.sin(angle/2)} 0", group="5",
                              contype="1",conaffinity="1",priority="1",solref=".005 1",
                              friction=f"{self.friction} .01 .01",rgba=".58 .61 .57 1")
                # Fill the full height under the level tread, including a vertical curb face.
                if hi==lo and hi>2*thick:
                    ET.SubElement(world,"geom",name=f"terrain_series_fill_{i}_{j}",type="box",
                                  pos=f"{(start+end)/2} 0 {base+hi/2-.001}",
                                  size=f"{(end-start)/2} {self.half_width} {hi/2}",group="5",
                                  contype="1",conaffinity="1",priority="1",solref=".005 1",
                                  friction=f"{self.friction} .01 .01",rgba=".58 .61 .57 1")
        torso=root.find(".//body[@name='TORSO']")
        if self.payload_kg>0:
            body=ET.SubElement(torso,"body",name="sample_payload",
                               pos=f"{self.payload_xy[0]} {self.payload_xy[1]} .085")
            moments=self.payload_kg*np.array([.10**2+.06**2,.16**2+.06**2,.16**2+.10**2])/12
            ET.SubElement(body,"inertial",pos="0 0 0",mass=str(self.payload_kg),
                          diaginertia=" ".join(map(str,moments)))
        dx,dy,dz,pitch,yaw=self.mount
        theta=np.radians(20+pitch); yaw=np.radians(yaw)
        cam=root.find(".//camera[@name='depth_camera']")
        cam.set("pos",f"{.25228+dx} {-.0005+dy} {.0741+dz}")
        cam.set("xyaxes"," ".join(map(str,[np.sin(yaw),-np.cos(yaw),0.,
                  np.sin(theta)*np.cos(yaw),np.sin(theta)*np.sin(yaw),np.cos(theta)])))


def layout(case,seed,variant,heldout=False):
    r=np.random.default_rng(np.random.SeedSequence([seed,9007]))
    scene=(make_stress_scene(case,seed,True) if variant and case in STRESS_CASES
           else make_scene(case,seed,heldout=heldout))
    scene.friction=float(r.uniform(.38,.70) if variant else r.uniform(.65,1.))
    if variant and case=="curb":
        scene.height=float(r.uniform(.075,.135))
    if variant and case=="ramp":
        scene.height=float(r.uniform(.16,.29))
        scene.feature_end_x=scene.feature_x+r.uniform(.80,1.25)
    stages=[]
    if variant==2:
        if case=="edge":
            a=scene.feature_x-r.uniform(.71,.87)
            stages=[(a,a+.13,a+.23,a+.40,r.uniform(.025,.065))]
        else:
            a=max(scene.feature_end_x, max((b for _,b,_ in scene.seams),default=0.))+r.uniform(.45,.64)
            if case=="indoor":
                a=max(a,scene.feature_x+1.6)
            w=r.uniform(.32,.53); h=r.uniform(.045,.115)
            stages=[(a,a+w,a+w+.28,a+2*w+.28,h)]
            a=stages[-1][3]+r.uniform(.29,.46)
            stages.append((a,a,a+r.uniform(.10,.18),a+.21,r.uniform(.025,.065)))
            scene.goal=(max(scene.goal[0],stages[-1][3]+.72),scene.goal[1])
    if variant and case in ("indoor","sidewalk"):
        xx=scene.feature_x+r.uniform(.64,.92)
        side=float(r.choice([-1,1]))
        yy=side*(scene.half_width*(.72 if case=="sidewalk" else .84))
        scene.boxes+=(Box(xx,yy,.08,.09,0.,.72,"hazard_added_stand"),)
    payload=float(r.uniform(.25,2.25)) if variant else (float(r.uniform(.05,.6)) if r.random()<.3 else 0.)
    factor=1. if variant else .45
    mount=tuple(factor*np.asarray([r.uniform(-.018,.018),r.uniform(-.014,.014),r.uniform(-.018,.018),
                   r.uniform(-4.5,4.5),r.uniform(-3.5,3.5)]))
    values={f.name:getattr(scene,f.name) for f in fields(Scene)}
    return ExpandedScene(**values,stages=tuple(stages),payload_kg=payload,
                         payload_xy=tuple(r.uniform([-.055,-.030],[.055,.030])),mount=mount)


def appearance(seed):
    r=np.random.default_rng(np.random.SeedSequence([seed,9009]))
    # Most windows persist several seconds; a clean interval remains between events.
    return (int(r.integers(0,25)),int(r.integers(40,90)),int(r.integers(20,40)),
            int(r.integers(0,16)),int(r.integers(0,7)),int(r.integers(5,13)),int(r.integers(3,8)),
            float(r.uniform(-.04,.04)),int(r.integers(1,4)))


def targets(scene,x,y,yaw,t):
    truth=scene.truth(x,y,yaw,t)
    return np.stack([truth[h] for h in HEADS])


def check_stages(scene,model,data):
    for a,b,c,d,h in scene.stages:
        for x1,x2 in ((a,b),(b,c),(c,d)):
            if x2<=x1: continue
            x=(x1+x2)/2
            ray=mujoco.mj_ray(model,data,np.array([x,0.,2.]),np.array([0.,0.,-1.]),
                              np.array([0,0,0,0,0,1],np.uint8),1,-1,np.empty(1,np.int32))
            if abs(2.-ray-scene.floor_height(x,0.))>.001:
                raise ValueError("Analytic terrain height differs from collision surface")


def norm_arrays(rows,case,seed,variant):
    depth,clean,angles,target,step,t,pose,aug=zip(*rows)
    n=len(rows)
    return dict(depth=np.asarray(depth,np.float16),clean_depth=np.asarray(clean,np.float16),
                angles=np.asarray(angles,np.float32),target=np.asarray(target,np.float32),
                case_id=np.full(n,CASES.index(case),np.uint8),layout_seed=np.full(n,seed,np.int32),
                variant=np.full(n,variant,np.uint8),step=np.asarray(step,np.uint16),
                time_s=np.asarray(t,np.float32),pose_xyyaw=np.asarray(pose,np.float32),
                aug_kind=np.asarray(aug,np.uint8))


def static_rows(scene,seed,count,*,image_corrupt=corrupt):
    r=np.random.default_rng(seed)
    m=create_model(scene);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    cam=DepthCamera(m,d,scene,r)
    check_stages(scene,m,d)
    cfg=appearance(seed); rows=[];step=0
    features=[scene.feature_x,*[a for a,*_ in scene.stages]]
    if scene.seams:
        features.append(scene.seams[len(scene.seams)//2][0])
    while len(rows)<count:
        t=float(r.uniform(0.,14.))
        x=float(r.uniform(-.15,scene.goal[0]-.2))
        if r.random()<.68:
            x=float(r.choice(features)-r.uniform(-.28,1.95))
        y=float(r.uniform(-.86,.86))
        ped=scene.pedestrian_xy(t)
        if ped and r.random()<.65:
            x=ped[0]-r.uniform(.30,2.0);y=ped[1]+r.uniform(-.64,.64)
        x=np.clip(x,-.33,scene.goal[0]+.15)
        if scene.case=="edge":x=min(x,scene.edge_x-.17)
        roll,pitch=np.clip(r.normal(0,.08,2),-.22,.22)
        yaw=scene.heading+r.uniform(-.88,.88)
        z=scene.floor_height(x,y)+r.uniform(.27,.39)
        camera_pose(d,(x,y),z,(roll,pitch,yaw))
        scene.update(m,d,t);mujoco.mj_forward(m,d)
        clean,_=cam.capture(t,corrupt=False)
        # Nearest-hit image is reused at this pose; perturb only observed depths.
        native=clean.copy()
        native[r.random(clean.shape)<r.uniform(.006,.050)]=0
        valid=native>0
        native[valid]=np.clip(native[valid]+r.normal(0,.002+.0015*native[valid]**2),.20,4.)
        if scene.loss_interval is not None and scene.loss_interval[0]<=t<scene.loss_interval[1]:
            step+=1;continue
        depth,aug=image_corrupt(native,step,r,cfg)
        if np.any(depth):
            rows.append((depth,clean,(roll,pitch),targets(scene,x,y,yaw,t),step,t,(x,y,yaw),aug))
        step+=1
    return rows,{"attempted_states":step,"termination":"static_pose_draws"}


def rollout_rows(scene,seed,teacher,cap,split,*,controller_factory=None,image_corrupt=corrupt,
                 horizon_s=26.,include_teacher_stats=False):
    if controller_factory is None:
        _,controller_factory=frozen_modules(teacher)
    ctrl=controller_factory(Path(teacher)/"vision.onnx",mode="learned")
    action_reasons = {}
    env=WalkEnv(scene.case,seed,mode="development",scene_factory=lambda *a,**kw: scene)
    r=np.random.default_rng(seed);cfg=appearance(seed);rows=[];steps=0;reason="time_limit"
    try:
        obs=env.reset();check_stages(scene,env.robot.model,env.robot.data)
        while obs["t"]<horizon_s:
            t=float(obs["t"])
            depth,aug=image_corrupt(obs["depth"],steps,r,cfg)
            action=ctrl.act(dict(obs,depth=depth,valid=depth>0))
            if include_teacher_stats:
                action_reasons[ctrl.last_reason] = 1 + action_reasons.get(ctrl.last_reason, 0)
            if np.any(depth):
                clean,_=env.camera.capture(t,corrupt=False)
                body=env.robot.data.xmat[env.body].reshape(3,3)
                x,y=env.robot.data.xpos[env.body,:2];yaw=np.arctan2(body[1,0],body[0,0])
                rows.append((depth,clean,(obs["roll"],obs["pitch"]),targets(scene,x,y,yaw,t),
                             steps,t,(float(x),float(y),float(yaw)),aug))
            obs,info=env.step(action);steps+=1
            if info["fallen"] or info["collision"] or info["reached"]:
                reason="fallen" if info["fallen"] else ("collision" if info["collision"] else "reached")
                break
            if scene.case=="edge" and t>9 and ctrl.last_reason=="downward_edge":
                reason="edge_stop";break
    finally:
        env.close()
    if not rows: raise ValueError("Rollout had no valid frames")
    if len(rows)>cap:
        take=np.linspace(0,len(rows)-1,cap,dtype=int)
        if split=="train":
            keep=take[::2];extra=np.setdiff1d(np.arange(len(rows)),keep)
            risk=np.asarray([.45+max(1-rows[j][3][0].min(),rows[j][3][1:].max()) for j in extra])
            take=np.sort(np.r_[keep,r.choice(extra,cap-len(keep),False,p=risk/risk.sum())])
        rows=[rows[j] for j in take]
    report={"attempted_states":steps,"termination":reason}
    if include_teacher_stats:
        report.update(teacher_class=type(ctrl).__module__+"."+type(ctrl).__name__,
                      action_reasons=action_reasons,finish_extra_speed=ctrl.finish_extra_speed)
    return rows,report


def collect(task):
    kind,split,case,seed,variant,cap,teacher=task
    scene=layout(case,seed,variant,heldout=split=="test")
    if kind=="static":
        rows,report=static_rows(scene,seed,cap)
    else:
        rows,report=rollout_rows(scene,seed,teacher,cap,split)
    arrays=norm_arrays(rows,case,seed,variant)
    return arrays,dict(case=case,seed=seed,variant=variant,frames=len(rows),
                       layout=asdict(scene),appearance=appearance(seed),**report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=("static","rollout"),required=True)
    p.add_argument("--split",choices=("train","val","test"),required=True)
    p.add_argument("--out",type=Path,default=Path("expanded"));p.add_argument("--workers",type=int,default=7)
    p.add_argument("--layouts",type=int,help="Number of layouts per base case")
    p.add_argument("--poses",type=int,help="Exact valid poses per static layout or maximum frames per rollout")
    p.add_argument("--teacher-package",type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args();kind=args.kind;split=args.split
    out=args.out/kind;out.mkdir(parents=True,exist_ok=True);file=out/(split+".npz")
    if file.exists():p.error(f"Output already exists: {file}")
    teacher=str(args.teacher_package.resolve())
    defaults={"static":(52,8,264,128),"rollout":(32,5,145,128)}
    train,hold,train_cap,hold_cap=defaults[kind]
    layouts=args.layouts or (train if split=="train" else hold)
    cap=args.poses or (train_cap if split=="train" else hold_cap)
    if not 1<=layouts<=900 or not 2<=cap<=2048:p.error("Invalid per-case layout/frame count")
    start=(16000000 if kind=="static" else 26000000)+("train","val","test").index(split)*1000000
    tasks=[(kind,split,case,start+i*1000+j,j%3,cap,teacher)
           for j in range(layouts) for i,case in enumerate(CASES)]
    chunks=[];records=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for arrays,rec in pool.map(collect,tasks):
            chunks.append(arrays);records.append(rec)
            if len(records)%64==0:print(kind,split,len(records),"layouts",flush=True)
    data={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    tmp=file.with_suffix(".part")
    with tmp.open("wb") as f:np.savez_compressed(f,**data)
    report={"kind":kind,"split":split,"method":"independent sampled poses" if kind=="static" else "frozen policy closed-loop MuJoCo",
            "cases":CASES,"heads":HEADS,"variant_names":["basic","challenging","sequential"],
            "frames":len(data["depth"]),"layouts":len(records),"records":records,
            "camera_mount_units":["dx_m","dy_m","dz_m","pitch_deg","yaw_deg"],
            "payload":"Additional mass (kg) above the 12.7 kg Lite3; simulated, layout-specific.",
            "mujoco":mujoco.__version__}
    if kind=="rollout":
        report["teacher_sha256"]={f:hashlib.sha256((Path(teacher)/f).read_bytes()).hexdigest()
                                  for f in ("vision.onnx","vision.controller.json","policy.py","avoidance.py")}
    (out/(split+".json")).write_text(json.dumps(report,ensure_ascii=False),encoding="utf-8")
    os.replace(tmp,file)
    print(file,len(data["depth"]),len(records),flush=True)


if __name__=="__main__":
    main()
