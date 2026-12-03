"""Offline planar static-obstacle clearance using DeepRoboticsLab/Lite3_Navigation's example footprint.

The official TEB example uses a 0.60 x 0.40 m polygon and a separate 0.15 m obstacle-distance setting.
This audit reprojects measured body poses onto that polygon. It does not replace MuJoCo contact tests.
"""
import argparse
import json
from pathlib import Path
import numpy as np

CORNERS=np.array([[-.30,-.20],[-.30,.20],[.30,.20],[.30,-.20]])
CLEARANCE=.15

def point_edges(points,polygon):
    start=polygon[:,None,:,:]
    edges=np.roll(start,-1,axis=2)-start
    delta=points[:,:,None,:]-start
    frac=np.clip(np.sum(delta*edges,axis=-1)/np.maximum(np.sum(edges*edges,axis=-1),1e-12),0,1)
    return np.linalg.norm(delta-frac[:,:,:,None]*edges,axis=-1).min(axis=(1,2))

def distance_series(pose,box):
    x,y,hx,hy,*_=box
    c,s=np.cos(pose[:,2]),np.sin(pose[:,2])
    ux=np.stack((c,s),axis=1);uy=np.stack((-s,c),axis=1)
    body=pose[:,:2,None]+ux[:,:,None]*CORNERS[:,0]+uy[:,:,None]*CORNERS[:,1]
    body=body.transpose(0,2,1)
    obstacle=np.broadcast_to(np.array([[x-hx,y-hy],[x-hx,y+hy],[x+hx,y+hy],[x+hx,y-hy]]),(len(pose),4,2))
    dx,dy=x-pose[:,0],y-pose[:,1]
    overlap=(abs(dx)<=hx+.30*abs(c)+.20*abs(s)) & (abs(dy)<=hy+.30*abs(s)+.20*abs(c))
    overlap &= (abs(dx*c+dy*s)<=.30+hx*abs(c)+hy*abs(s)) & (abs(-dx*s+dy*c)<=.20+hx*abs(s)+hy*abs(c))
    return np.where(overlap,0.,np.minimum(point_edges(body,obstacle),point_edges(obstacle,body)))

def audit(folder):
    report=json.loads((folder/"report.json").read_text(encoding="utf-8"))
    rows=[]
    for e in report["episodes"]:
        trace=json.loads((folder/e["trace"]).read_text(encoding="utf-8"))
        boxes=trace["setup"]["scene"]["boxes"]
        if not boxes: continue
        steps=trace["steps"]
        pose=np.array([[s["x"],s["y"],s["yaw"]] for s in steps])
        dist=np.stack([distance_series(pose,b) for b in boxes],axis=1)
        i,j=np.unravel_index(np.argmin(dist),dist.shape)
        rows.append(dict(layout=e["layout"],seed=e["seed"],passed=e["passed"],sim_contact=e["collision"],
                         min_static_gap_m=float(dist[i,j]),nearest_static_box=boxes[j][-1],time_s=steps[i]["t"],
                         samples_below_15cm=int(np.count_nonzero(dist.min(axis=1)<CLEARANCE)),samples=len(steps)))
    return dict(eligible_episodes=len(rows),below_reference_clearance=sum(x["min_static_gap_m"]<CLEARANCE for x in rows),
                planar_footprint_overlap=sum(x["min_static_gap_m"]<=1e-9 for x in rows),episodes=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--reports",nargs="+",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path);a=p.parse_args()
    if a.out.exists():p.error("Use a new output")
    results={f.as_posix():audit(f) for f in a.reports}
    a.out.write_text(json.dumps(results,indent=2),encoding="utf-8")
if __name__=="__main__":main()

