"""Collect frozen-policy MuJoCo trajectories and label their perceptual targets.

This is one supervised aggregation pass on the visited states. The targets
describe terrain, not expert motor actions. No policy is updated here.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


CASES = ("indoor", "threshold", "sidewalk", "ramp", "curb", "pedestrian", "edge", "depth_loss")
HEADS = ("free", "lift", "drop", "person")
AUGMENTATIONS = ("native", "occlusion", "depth_noise", "occlusion_and_depth_noise")
SPLIT_SEEDS = {"train": 2400000, "val": 2800000}


@lru_cache(maxsize=1)
def frozen_modules(package):
    """Load all relative imports from the delivered teacher, including its ONNX files."""
    package = Path(package)
    alias = "_lite3_rollout_teacher"
    spec = importlib.util.spec_from_file_location(
        alias, package/"__init__.py", submodule_search_locations=[str(package)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    env = importlib.import_module(alias+".env")
    policy = importlib.import_module(alias+".policy")
    return env.WalkEnv, policy.Controller


def corrupt(original, step, rng, schedule):
    """Intermittent camera-sized local holes and range-dependent stereo disturbances."""
    phase, period, duration, cx, cy, width, height, bias, kind = schedule
    if (step+phase) % period >= duration or kind == 0:
        return original, 0
    kind = 1 + (kind-1 + (step+phase)//period) % 3
    out = original.copy()
    if kind in (1,3):
        # The patch moves slowly over adjacent frames of this trajectory.
        x = int(np.clip(cx+3*np.sin(step/17), 0, 24-width))
        y = int(np.clip(cy+np.cos(step/19), 0, 12-height))
        out[y:y+height,x:x+width] = 0.
    if kind in (2,3):
        valid = out > 0.
        error = rng.normal(bias, .005 + .003*out[valid]**2)
        out[valid] = np.clip(out[valid]+error, .20, 4.)
        out[rng.random(out.shape) < .045] = 0.
    return out, kind


def collect(task):
    case_id, index, seed, package, cap, split = task
    case = CASES[case_id]
    env_cls, controller_cls = frozen_modules(package)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 31]))
    env = env_cls(case, seed, mode="development")
    controller = controller_cls(Path(package)/"vision.onnx", mode="learned")
    # Half of trajectories execute the old policy on the augmented observation,
    # adapting the distribution of visited states while its weights stay frozen.
    degraded_policy_input = bool(index % 2)
    schedule = (rng.integers(0,25),rng.integers(21,42),rng.integers(10,21),
                rng.integers(0,16),rng.integers(0,7),rng.integers(5,12),rng.integers(3,8),
                rng.uniform(-.025,.025),1+index%3)
    rows = []
    steps = 0
    discarded_full_loss = 0
    reason = "time_limit"
    try:
        obs = env.reset()
        while obs["t"] < 20:
            source = np.asarray(obs["depth"],np.float32)
            depth, aug = corrupt(source, steps, rng, schedule)
            observation = dict(obs, depth=depth, valid=depth>0) if degraded_policy_input else obs
            action = controller.act(observation)
            if np.any(depth > 0):
                clean, _ = env.camera.capture(obs["t"],corrupt=False)
                body = env.robot.data.xmat[env.body].reshape(3,3)
                x,y = env.robot.data.xpos[env.body,:2]
                yaw = np.arctan2(body[1,0],body[0,0])
                truth = env.scene.truth(x,y,float(yaw),float(obs["t"]))
                target = np.asarray([truth[k] for k in HEADS],np.float32)
                priority = max(1.-target[0].min(),target[1:].max())
                rows.append((depth.astype(np.float16),clean.astype(np.float16),source.astype(np.float16),
                             (obs["roll"],obs["pitch"]),target,steps,obs["t"],aug,
                             (float(x),float(y),float(yaw)),tuple(action),float(priority)))
            else:
                # All-invalid inputs have no identifiable sector labels; the runtime
                # tests this event with its stop/recovery rule.
                discarded_full_loss += 1
            obs, info = env.step(action)
            steps += 1
            if info["reached"] or info["collision"] or info["fallen"]:
                reason = "fallen" if info["fallen"] else ("collision" if info["collision"] else "reached")
                break
            # Avoid an arbitrarily long tail of near-identical, correctly stopped states.
            if case == "edge" and controller.last_reason == "downward_edge" and obs["t"] > 8.:
                reason = "edge_stop"
                break
    finally:
        env.close()

    if not rows:
        raise ValueError(f"No usable observations for {case} {seed}")
    count = min(cap,len(rows))
    # Keep temporal coverage plus harder terrain states, without duplicate timesteps.
    if count < len(rows) and split == "val":
        rows = [rows[k] for k in np.linspace(0,len(rows)-1,count,dtype=int)]
    elif count < len(rows):
        coverage = np.linspace(0,len(rows)-1,max(1,count//2),dtype=int)
        rest = np.setdiff1d(np.arange(len(rows)),coverage)
        weights = np.asarray([.35+1.5*rows[k][-1]+.5*(rows[k][7]!=0) for k in rest])
        extra = rng.choice(rest,count-len(coverage),replace=False,p=weights/weights.sum())
        rows = [rows[k] for k in sorted(np.r_[coverage,extra])]
    d,clean,source,angles,target,step,time,aug,pose,action,priority = zip(*rows)
    arrays = dict(depth=np.stack(d),clean_depth=np.stack(clean),source_depth=np.stack(source),
                  angles=np.asarray(angles,np.float32),target=np.asarray(target,np.float32),
                  case_id=np.full(count,case_id,np.uint8),layout_seed=np.full(count,seed,np.int32),
                  episode_id=np.full(count,seed,np.int32),step=np.asarray(step,np.uint16),
                  time_s=np.asarray(time,np.float32),aug_kind=np.asarray(aug,np.uint8),
                  policy_augmented=np.full(count,degraded_policy_input,bool),
                  pose_xyyaw=np.asarray(pose,np.float32),executed_action=np.asarray(action,np.float32))
    report = dict(case=case,layout_seed=seed,episode_id=seed,observed_steps=steps,
                  discarded_full_loss=discarded_full_loss,selected_frames=count,termination=reason,
                  policy_augmented=degraded_policy_input,heldout_geometry=False,
                  corruption_schedule={key:float(v) for key,v in zip(
                      ("phase_steps","period_steps","duration_steps","patch_x","patch_y",
                       "patch_width","patch_height","bias_m","first_kind"),schedule)})
    return arrays,report


def summarize(data):
    n = len(data["depth"])
    target = data["target"]
    fractions = np.stack((1-target[:,0],target[:,1],target[:,2],target[:,3]),axis=1)
    def portion(mask):
        return {"count":int(mask.sum()),"fraction":round(float(mask.mean()),5)}
    return dict(frames=n,episodes=len(np.unique(data["episode_id"])),
                cases={k:portion(data["case_id"]==i) for i,k in enumerate(CASES)},
                augmentation={k:portion(data["aug_kind"]==i) for i,k in enumerate(AUGMENTATIONS)},
                any_sector_over_025={k:portion(fractions[:,j].max(axis=1)>.25)
                                     for j,k in enumerate(("obstructed","lift","drop","person"))},
                actual_policy_degraded=portion(data["policy_augmented"] & (data["aug_kind"]>0)),
                mean_valid_fraction=round(float((data["depth"]>0).mean()),5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-package",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--train-layouts",type=int,default=12,help="Per case")
    parser.add_argument("--val-layouts",type=int,default=2,help="Per case")
    parser.add_argument("--cap",type=int,default=122,help="Maximum selected states per trajectory")
    parser.add_argument("--prior-manifest",type=Path,help="Previous static-pose train/validation layout manifest")
    args = parser.parse_args()
    if not (1 <= args.train_layouts <= 500 and 1 <= args.val_layouts <= 500 and args.cap >= 2):
        parser.error("Use 1–500 layouts per case and a cap of at least 2 frames")
    package = args.teacher_package.resolve()
    if args.out.exists():
        parser.error("Choose a new output directory")
    old_manifest = args.prior_manifest or package.parent/"结果"/"训练数据"/"manifest.json"
    reserved = {186701,291073,437719}
    if old_manifest.exists():
        old = json.loads(old_manifest.read_text(encoding="utf-8"))
        reserved.update(row["layout_seed"] for group in ("train","val") for row in old[group])
    elif args.prior_manifest:
        parser.error("Prior dataset manifest missing")
    signature = {}
    for name in ("vision.onnx","assets/lite3_gait.onnx","assets/Lite3.xml","policy.py","env.py","terrain.py","robot.py","avoidance.py"):
        signature[name] = hashlib.sha256((package/name).read_bytes()).hexdigest()
    output = args.out
    output.mkdir(parents=True)
    import mujoco
    import onnxruntime
    manifest = dict(mujoco=mujoco.__version__,onnxruntime=onnxruntime.__version__,
                    frame_selection={"train":"Uniform temporal coverage plus risk-weighted draws without replacement",
                                     "val":"Uniform temporal coverage, no use of labels for selection"},
                    method="Frozen-policy supervised terrain-label aggregation, one pass",teacher_sha256=signature,
                    heads=HEADS,cases=CASES,augmentations=AUGMENTATIONS,
                    fields={"clean_depth":"Ideal noiseless optical-depth raycast from the same pose",
                            "source_depth":"Native sensor observation before supplementary corruption",
                            "depth":"Paired training input; identical to source_depth where aug_kind is zero",
                            "target":"Privileged geometry labels only; same labels for all views of this pose",
                            "executed_action":"Frozen controller output; retained for provenance only",
                            "policy_augmented":"If true the controller received depth, otherwise source_depth",
                            "pose_xyyaw":"Privileged per-frame provenance, excluded from model inputs"},
                    split_rule="One trajectory per layout; disjoint numerical seed blocks per split and case",
                    references=["https://proceedings.mlr.press/v15/ross11a.html","https://arxiv.org/abs/2201.08117"],
                    splits={},episodes={})
    used = set(reserved)
    for split,layouts in (("train",args.train_layouts),("val",args.val_layouts)):
        tasks = [(i,j,SPLIT_SEEDS[split]+i*1000+j,str(package),args.cap,split) for i in range(len(CASES)) for j in range(layouts)]
        seeds = {t[2] for t in tasks}
        if seeds & used or any(s//1000 in (631,751) for s in seeds):
            raise ValueError("Layout seed crosses a reserved split")
        used.update(seeds)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            chunks = list(pool.map(collect,tasks))
        data = {k:np.concatenate([arrays[k] for arrays,_ in chunks]) for k in chunks[0][0]}
        np.savez_compressed(output/f"{split}.npz",**data)
        manifest["splits"][split] = summarize(data)
        manifest["episodes"][split] = [record for _,record in chunks]
        print(split,manifest["splits"][split]["frames"],"frames",len(seeds),"layouts",flush=True)
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
