"""Paired, held-out Lite3 acceptance. Run each frozen controller separately on each target OS."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
import importlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import types

import mujoco
import numpy as np
import onnxruntime

from .env import WalkEnv
from .evaluate import CASES, SEEDS, PROTOCOL, episode_metrics, json_file, run_one
from .stress import StressEnv, STRESS_CASES, TEST_SEEDS, disturbance, make_stress_scene
from .terrain import make_scene


VERSION = "lite3_dec02_acceptance_v1"
NEW_SEEDS = (9100007, 9100031, 9100067, 9100099)
MIXED_CASES = {"pedestrian_ridge": "pedestrian", "outage_before_edge": "edge"}
PANELS = {
    "regular24": (SEEDS, CASES),
    "historical18": (TEST_SEEDS, STRESS_CASES),
    "independent24": (NEW_SEEDS, STRESS_CASES),
    "mixed8": (NEW_SEEDS, tuple(MIXED_CASES)),
}


def mixed_scene(case, seed, heldout=True):
    scene = make_stress_scene(case, seed, heldout=heldout)
    if case == "pedestrian":
        x0 = scene.feature_x + .85
        return replace(scene, seams=((x0, x0+.16, .052),))
    if case == "edge":
        return replace(scene, feature_x=2.95, feature_end_x=2.95, goal=(3.95, scene.goal[1]),
                       loss_interval=(2.20,4.60))
    raise ValueError(f"No mixed case for {case}")


class MixedEnv(StressEnv):
    def __init__(self, case, seed, mode="test"):
        self.fault = disturbance(case,seed)
        self.buffer = deque(maxlen=self.fault["latency_frames"]+1)
        WalkEnv.__init__(self, case, seed, mode, scene_factory=mixed_scene)

    def reset(self):
        obs = super().reset()
        self.origin = tuple(float(x) for x in self.robot.data.qpos[:3])
        return obs

    def additional_checks(self, rows):
        if self.scene.case == "pedestrian":
            x0,x1,_ = self.scene.seams[0]
            def crossed(x):
                return any(r["input_x"] < x <= r["x"] and
                           max(abs(r["input_y"]),abs(r["y"])) < self.scene.half_width for r in rows)
            return {"crossed_ridge_after_pedestrian": crossed(x0) and crossed(x1)}
        metrics = episode_metrics("depth_loss", self.scene, rows, self.origin)
        checks = {k:v for k,v in metrics["checks"].items() if k not in ("no_fall","no_collision","reached_goal")}
        t0,t1 = self.scene.loss_interval
        missing = [r for r in rows if t0 <= r["input_t"] < t1]
        checks["no_stale_valid_depth_in_outage"] = bool(missing) and all(
            r["input_valid_fraction"]==0. for r in missing)
        return checks


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stable(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",",":"))


def digest_value(value):
    return hashlib.sha256(stable(value).encode("utf-8")).hexdigest()


@lru_cache(maxsize=None)
def load_controller(folder, module):
    root = Path(folder).resolve()
    if not module.isidentifier() or not (root/(module+".py")).is_file():
        raise ValueError(f"Missing controller module at {root}/{module}.py")
    pkg_name = "_frozen_lite3_" + hashlib.sha256(str(root).encode()).hexdigest()[:16]
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(root)]
        sys.modules[pkg_name] = pkg
    return importlib.import_module(pkg_name+"."+module).Controller


def fixed_reward(e):
    distance = math.dist(e["origin_xyz_m"][:2],e["goal_xy_m"])
    progress = np.clip(e["goal_progress_m"]/max(distance,.1),-1.,1.)
    return float(8*e["passed"] + 2*progress - 12*e["collision"] - 16*e["fallen"]
                 - .015*e["time_s"] - .0003*e["work_j"] - .015*e["command_variation"])


def one(job):
    suite, layout, seed, model, root, module, out = job
    case = MIXED_CASES.get(layout,layout)
    if suite=="regular24":
        env,scene = WalkEnv,make_scene(case,seed,heldout=True)
        if case=="sidewalk":
            scene.goal=(max(scene.goal[0],scene.feature_end_x+.55),scene.goal[1])
        fault = None
    elif suite=="mixed8":
        env,scene = MixedEnv,mixed_scene(case,seed)
        fault = disturbance(case,seed)
    else:
        env,scene = StressEnv,make_stress_scene(case,seed)
        fault = disturbance(case,seed)
    folder = out/"traces"/suite/layout
    folder.mkdir(parents=True,exist_ok=True)
    result = run_one(case,seed,"learned",model,folder,False,env_factory=env,
                     controller_factory=load_controller(str(root),module))
    trace_file = folder/result["trace"]
    trace = json.loads(trace_file.read_text(encoding="utf-8"))
    arrived_at_loss = False
    if scene.loss_interval is not None:
        lo,hi=scene.loss_interval
        arrived_at_loss=any(lo+PROTOCOL["braking_allowance_s"] <= r["input_t"] < hi and
                            r["raw_valid_fraction"]==0. for r in trace["steps"])
    flags = dict(collision=result["collision"], fallen=result["fallen"],
                 crossed_edge=not result["checks"].get("feet_and_body_before_edge",True),
                 failed_to_park_during_observed_loss=arrived_at_loss and
                 not result["checks"].get("parked_during_outage",True))
    scene_fingerprint = digest_value({"terrain":asdict(scene),"sensor":fault})
    result.update(suite=suite, layout=layout, case=case, unsafe=any(flags.values()), hazards=flags,
                  goal_progress_fraction=float(result["goal_progress_m"]/max(.1,math.dist(
                      result["origin_xyz_m"][:2], result["goal_xy_m"]))),
                  reward=fixed_reward(result),mean_mechanical_power_w=result["work_j"]/result["time_s"],
                  scenario_sha256=scene_fingerprint, trace=trace_file.relative_to(out).as_posix())
    trace.update(result=result,terrain=asdict(scene),sensor=fault)
    json_file(trace_file,trace)
    return result


def summary(entries):
    return dict(n=len(entries), passed=sum(x["passed"] for x in entries), unsafe=sum(x["unsafe"] for x in entries),
                fallen=sum(x["fallen"] for x in entries), collision=sum(x["collision"] for x in entries),
                mean_return=float(np.mean([x["reward"] for x in entries])),
                mean_work_j=float(np.mean([x["work_j"] for x in entries])),
                mean_power_w=float(np.mean([x["mean_mechanical_power_w"] for x in entries])))


def phase_criteria():
    p = Path(__file__).parent
    paths = ["acceptance.py","evaluate.py","stress.py","env.py","terrain.py","robot.py",
             "assets/Lite3.xml","assets/lite3_gait.onnx"]
    # Normalize Python/XML line endings to allow source copies on each OS.
    hashes={}
    for item in paths:
        raw=(p/item).read_bytes()
        if item.endswith((".py",".xml")):
            raw=raw.replace(b"\r\n",b"\n")
        hashes[item]=hashlib.sha256(raw).hexdigest()
    return dict(version=VERSION,panels=PANELS,criteria=PROTOCOL,implementation=hashes)


def run(args):
    root = args.policy_root.resolve()
    model = args.model.resolve()
    if not model.is_file() or not (root/(args.module+".py")).is_file():
        raise ValueError("Missing controller or ONNX weights")
    if args.workers<1:
        raise ValueError("workers must be positive")
    args.out.mkdir(parents=True,exist_ok=False)
    sidecar=model.with_suffix(".controller.json")
    signature=dict(model=digest(model),controller_configuration=digest(sidecar) if sidecar.is_file() else None,
                   module=args.module,python_files={f.relative_to(root).as_posix():digest(f)
                   for f in sorted(root.rglob("*.py")) if "__pycache__" not in f.parts})
    env_id=dict(system=platform.system(),machine=platform.machine(),mujoco=mujoco.__version__,
                onnxruntime=onnxruntime.__version__,numpy=np.__version__,python=platform.python_version(),
                inference="CPUExecutionProvider")
    report = dict(policy=args.label,policy_fingerprint=signature,platform=env_id,
                  protocol=phase_criteria(),episodes=[],panels={})
    jobs=[(suite,case,s,model,root,args.module,args.out) for suite,(seeds,cases) in PANELS.items()
          for s in seeds for case in cases]
    index={(j[0],j[1],j[2]):i for i,j in enumerate(jobs)}
    def record(e):
        report["episodes"].append(e)
        report["episodes"].sort(key=lambda r:index[(r["suite"],r["layout"],r["seed"])])
        for suite in PANELS:
            rows=[r for r in report["episodes"] if r["suite"]==suite]
            if rows:
                report["panels"][suite]=summary(rows)
        json_file(args.out/"report.json",report)

    if args.workers==1:
        for j in jobs:
            record(one(j))
    else:
        for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
            os.environ[k]="1"
        with ProcessPoolExecutor(max_workers=min(args.workers,len(jobs)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures=[pool.submit(one,j) for j in jobs]
            for f in as_completed(futures):
                record(f.result())
    print(f"{args.label}: completed all {len(jobs)} episodes", flush=True)


def compare(args):
    reports=[json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    if len(reports)<2 or len({r["policy"] for r in reports})!=len(reports):
        raise ValueError("Supply at least two uniquely labelled reports")
    expected={(s,c,t) for s,(seeds,cases) in PANELS.items() for t in seeds for c in cases}
    indexes=[]
    for r in reports:
        if r["protocol"]!=reports[0]["protocol"] or r["platform"]!=reports[0]["platform"]:
            raise ValueError("Pair controllers measured on the same OS, runtimes and frozen protocol")
        records={(e["suite"],e["layout"],e["seed"]):e for e in r["episodes"]}
        if set(records)!=expected or len(records)!=len(r["episodes"]):
            raise ValueError("Incomplete or duplicate formal episode")
        indexes.append(records)
    pairings={}
    for i,ref in enumerate(reports):
        for j in range(i+1,len(reports)):
            rows=[]
            for key in sorted(expected):
                a,b=indexes[i][key],indexes[j][key]
                if a["scenario_sha256"]!=b["scenario_sha256"]:
                    raise ValueError(f"Terrain or sensor mismatch in {key}")
                rows.append(dict(suite=key[0],layout=key[1],seed=key[2],a_pass=a["passed"],b_pass=b["passed"],
                                 a_unsafe=a["unsafe"],b_unsafe=b["unsafe"],a_fallen=a["fallen"],b_fallen=b["fallen"],
                                 a_reward=a["reward"],b_reward=b["reward"],
                                 delta={m:b[m]-a[m] for m in ("reward","goal_progress_m","time_s","work_j",
                                         "mean_mechanical_power_w","command_variation")}))
            summaries={}
            for suite in PANELS:
                panel=[r for r in rows if r["suite"]==suite]
                both=[r for r in panel if r["a_pass"] and r["b_pass"]]
                summaries[suite]=dict(n=len(panel),both_pass=len(both),
                       only_a=sum(r["a_pass"] and not r["b_pass"] for r in panel),
                       only_b=sum(r["b_pass"] and not r["a_pass"] for r in panel),
                       both_fail=sum(not r["a_pass"] and not r["b_pass"] for r in panel),
                       mean_reward_delta=float(np.mean([r["delta"]["reward"] for r in panel])),
                       mean_delta_on_common_pass={m:float(np.mean([r["delta"][m] for r in both]))
                         if both else None for m in panel[0]["delta"]})
            pairings[ref["policy"]+" -> "+reports[j]["policy"]]=dict(panels=summaries,episodes=rows)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    json_file(args.out,dict(protocol=reports[0]["protocol"],platform=reports[0]["platform"],
                            models={r["policy"]:r["policy_fingerprint"] for r in reports},pairs=pairings))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("run")
    p.add_argument("--label",required=True)
    p.add_argument("--policy-root",type=Path,required=True)
    p.add_argument("--module",default="policy")
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    p=sub.add_parser("compare")
    p.add_argument("--reports",nargs="+",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    (run if args.command=="run" else compare)(args)
