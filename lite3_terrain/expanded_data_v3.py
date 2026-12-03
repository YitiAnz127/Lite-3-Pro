"""Build V3 Lite3 sensor datasets and restore their byte-exact distribution parts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import hashlib
import importlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np

from .expanded_data import appearance, layout as previous_layout, norm_arrays, rollout_rows, static_rows
from .rollout_data import corrupt, frozen_modules
from .terrain import CASES
from .dataset import HEADS


VARIANTS = ("regular", "difficult", "series", "long_platform", "two_stage_crest")
SPLITS = ("train", "val", "test")
# A maximum of 900 layouts/case leaves non-overlapping 1000-wide slots within each split.
BASE = {"static": 30_000_000, "rollout": 35_000_000}
DEFAULTS = {"static": (104, 12, 272, 160), "rollout": (52, 6, 154, 142)}
PART_LIMIT = 80 * 1024**2


def layout_v3(case, seed, variant, heldout=False):
    """All added surfaces use identical collision geometry and supervision (ExpandedScene)."""
    if variant not in range(len(VARIANTS)):
        raise ValueError(f"Unknown V3 layout variant {variant}")
    scene = previous_layout(case, seed, min(variant, 2), heldout=heldout)
    if variant < 3:
        return scene
    r = np.random.default_rng(np.random.SeedSequence((seed, 34_007)))
    # Start after all primary geometry and paving seams, where the base grade is level.
    start = max([scene.feature_end_x, *(b for _, b, _ in scene.seams)])
    if case == "indoor":
        start = max(start, scene.feature_x + 1.65)
    if case == "edge":
        # Keep the actual 40 cm cliff as the stopping objective; every new support is before it.
        a = scene.feature_x - r.uniform(.87, 1.02)
        b = a + r.uniform(.15, .20)
        c = b + r.uniform(.31, .39)
        scene.stages = ((a,b,c,c+r.uniform(.14,.20),r.uniform(.03,.075)),)
    else:
        a = start + r.uniform(.43, .66)
        ascend = r.uniform(.52,.90)
        landing = r.uniform(.65,1.12)
        descend = r.uniform(.40,.76)
        h = r.uniform(.075,.15)
        b,c,d = a+ascend,a+ascend+landing,a+ascend+landing+descend
        stages = [(a,b,c,d,h)]
        if variant == 4:
            a = d + r.uniform(.30,.55)
            b = a if r.random() < .60 else a+r.uniform(.17,.34)
            c = b+r.uniform(.29,.55)
            stages.append((a,b,c,c+r.uniform(.23,.47),r.uniform(.04,.085)))
        scene.stages = tuple(stages)
        scene.goal = (max(scene.goal[0],stages[-1][3]+.75),scene.goal[1])
    scene.friction = float(r.uniform(.36,.85))
    scene.payload_kg = float(r.uniform(.10,2.60))
    scene.payload_xy = tuple(r.uniform([-.065,-.035],[.065,.035]))
    scene.mount = tuple(r.uniform([-.020,-.015,-.02,-5.0,-3.7],[.020,.015,.02,5.0,3.7]))
    return scene


def disturb(native, step, rng, schedule):
    """Alternate ordinary partial dropout with a persistent stripe or graded range distortion."""
    result, kind = corrupt(native, step, rng, schedule)
    phase, period, duration, cx, cy, width, height, bias, _ = schedule
    cycle, tick = divmod(step+phase,period)
    if tick >= duration or cycle % 3 != 2:
        return result, kind
    result = result.copy()
    if (cycle//3+cx)%2:
        boundary = int(np.clip(cx+2*np.sin(step/21),1,20))
        result[2:11,boundary:boundary+max(2,width//3)] = 0.
        return result, 4
    lo = max(0,min(9,cy))
    band = result[lo:lo+max(2,height//2)]
    valid = band > 0
    band[valid] = np.clip(band[valid]*(1.+bias*1.6) + rng.normal(0,.008,valid.sum()),.20,4.)
    return result, 5


@lru_cache(maxsize=1)
def teacher_factory(package):
    # Import the release's actual selector under its private namespace. The older
    # sampler imported policy.Controller directly and skipped terminal/safety wrappers.
    sidecar=Path(package)/"vision.controller.json"
    if json.loads(sidecar.read_text(encoding="utf-8")).get("variant") != "finish":
        raise ValueError("V3 rollouts require the pre-expansion finish controller; use --teacher-package pointing to commit 1507971.")
    frozen_modules(package)
    selector = importlib.import_module("_lite3_rollout_teacher.runtime_policy").load_policy
    expected = importlib.import_module("_lite3_rollout_teacher.finish_control").Controller
    def selected(path, mode="learned"):
        controller = selector(path,mode)
        if not isinstance(controller, expected) or not 0 < controller.finish_extra_speed <= .08:
            raise ValueError("Expected the active finish controller and its configured positive speed increment")
        return controller
    return selected


def collect(task):
    kind,split,i,index,seed,cap,teacher=task
    case, variant=CASES[i],index%len(VARIANTS)
    scene=layout_v3(case,seed,variant,heldout=split=="test")
    if kind=="static":
        rows,report=static_rows(scene,seed,cap,image_corrupt=disturb)
    else:
        rows,report=rollout_rows(scene,seed,teacher,cap,split,controller_factory=teacher_factory(teacher),
                                image_corrupt=disturb,horizon_s=31.,include_teacher_stats=True)
    return norm_arrays(rows,case,seed,variant), dict(case=case,seed=seed,variant=variant,
                    frames=len(rows),layout=asdict(scene),appearance=appearance(seed),**report)


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while block:=f.read(1024**2):
            h.update(block)
    return h.hexdigest()


def split_large(path):
    if path.stat().st_size<=95*1024**2:
        return
    directory=path.parent/(path.stem+".parts")
    directory.mkdir(exist_ok=True)
    entries=[]; whole=hashlib.sha256()
    with path.open("rb") as src:
        while data:=src.read(PART_LIMIT):
            filename=f"{path.name}.{len(entries)+1:03d}"
            (directory/filename).write_bytes(data)
            whole.update(data)
            entries.append(dict(name=filename,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    info=dict(filename=path.name,bytes=path.stat().st_size,sha256=whole.hexdigest(),parts=entries)
    (directory/"parts.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    # Read each saved piece in order; verify the actual combined bytes without a second permanent copy.
    restore(directory/"parts.json",None)


def restore(manifest,destination):
    spec=json.loads(manifest.read_text(encoding="utf-8"))
    if destination is not None and destination.exists():
        raise FileExistsError(destination)
    tmp=destination.with_name(destination.name+".partial") if destination is not None else None
    total=0;whole=hashlib.sha256()
    sink=tmp.open("xb") if tmp is not None else None
    try:
        for part in spec["parts"]:
            filename=part["name"]
            if Path(filename).name!=filename or "/" in filename or chr(92) in filename:
                raise ValueError("Invalid part name")
            h=hashlib.sha256();count=0
            with (manifest.parent/filename).open("rb") as f:
                while chunk:=f.read(1024**2):
                    count+=len(chunk);h.update(chunk);whole.update(chunk)
                    if sink is not None:sink.write(chunk)
            if count!=part["bytes"] or h.hexdigest()!=part["sha256"]:
                raise ValueError(f"Part checksum or size mismatch: {filename}")
            total+=count
        if total!=spec["bytes"] or whole.hexdigest()!=spec["sha256"]:
            raise ValueError("Combined checksum or size mismatch")
    except BaseException:
        if sink is not None:
            sink.close();tmp.unlink(missing_ok=True)
        raise
    if sink is not None:
        sink.close();os.rename(tmp,destination)


def build(kind,split,args,pool,teacher):
    directory=args.out/kind;directory.mkdir(parents=True,exist_ok=True)
    target=directory/(split+".npz")
    if target.exists():raise FileExistsError(target)
    train,hold,train_count,hold_count=DEFAULTS[kind]
    layouts=args.layouts or (train if split=="train" else hold)
    cap=args.frames or (train_count if split=="train" else hold_count)
    if not 1<=layouts<=900 or not 2<=cap<=2048:raise ValueError("Invalid per-case layout/frame count")
    start=BASE[kind]+1_000_000*SPLITS.index(split)
    tasks=[(kind,split,i,j,start+i*1000+j,cap,teacher) for j in range(layouts) for i in range(len(CASES))]
    pieces=[];records=[]
    for arrays,record in pool.map(collect,tasks):
        pieces.append(arrays);records.append(record)
        if len(records)%96==0:print(kind,split,len(records),"layouts",flush=True)
    data={k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    del pieces
    n=len(data["depth"])
    if len(np.unique(data["layout_seed"]))!=len(tasks) or not np.isfinite(data["target"]).all():
        raise ValueError("Layout IDs or targets failed validation")
    tmp=target.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**data)
    meta=dict(format_version=3,kind=kind,split=split,layouts=len(tasks),frames=n,
              cases=CASES,heads=HEADS,variants=VARIANTS,records=records,
              augmentations=["native","local dropout","range noise","dropout and noise","persistent vertical stripe","graded band noise"],
              case_counts=dict(Counter(r["case"] for r in records)),seed_base=start,
              frame_key=["layout_seed","step"],mujoco=mujoco.__version__)
    if kind=="rollout":
        meta["teacher_sha256"]={f:digest(Path(teacher)/f) for f in
            ("vision.onnx","vision.controller.json","runtime_policy.py","finish_control.py","brace_control.py",
             "command_filter.py","recovery_control.py","person_guard.py","stable_control.py","policy.py",
             "avoidance.py","assets/lite3_gait.onnx")}
    (directory/(split+".json")).write_text(json.dumps(meta,ensure_ascii=False),encoding="utf-8")
    os.replace(tmp,target)
    split_large(target)
    print(target,n,len(records),"verified",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("v3_data"));p.add_argument("--workers",type=int,default=8)
    p.add_argument("--kind",choices=("static","rollout","all"),default="all")
    p.add_argument("--split",choices=(*SPLITS,"all"),default="all")
    p.add_argument("--layouts",type=int);p.add_argument("--frames",type=int)
    p.add_argument("--teacher-package",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--restore",type=Path,help="Part manifest to reassemble")
    p.add_argument("--destination",type=Path,help="New restored NPZ path")
    args=p.parse_args()
    if args.restore:
        if args.destination is None:p.error("Pass --destination for restoration")
        restore(args.restore,args.destination);return
    if not 1<=args.workers<=8:p.error("Use between 1 and 8 CPU workers")
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[key]="1"
    teacher=str(args.teacher_package.resolve())
    kinds=("static","rollout") if args.kind=="all" else (args.kind,)
    splits=SPLITS if args.split=="all" else (args.split,)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in splits:
            for kind in kinds:build(kind,split,args,pool,teacher)


if __name__=="__main__":
    main()
