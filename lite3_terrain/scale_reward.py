"""Search fusion thresholds and optional temporal gain on paired physical development episodes."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
import hashlib
import importlib
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import onnxruntime as ort

from .acceptance import MixedEnv
from .env import WalkEnv
from .evaluate import PROTOCOL, run_one
from .expanded_data_v3 import layout_v3
from .finish_control import Controller as PublishedController
from .reward_fit import MONITOR, plateau, save_json
from .scale_control import configure_session
from .stress import StressEnv, disturbance
from .tune_commands import episode_return


# Previously known fixed-suite failure modes are explicitly calibration examples here.
FIT = (("regular","pedestrian",291073), ("stress","curb",9100067),
       ("stress","threshold",751027), ("stress","ramp",9100031),
       ("sequence","curb",41000013), ("sequence","threshold",41000037),
       ("sequence","pedestrian",41000053), ("sequence","depth_loss",41000079))
CONFIRM = (("regular","indoor",186701), ("stress","curb",751063),
           ("mixed","pedestrian",9100099), ("stress","edge",751001),
           ("sequence","curb",41100017), ("sequence","ramp",41100031),
           ("sequence","threshold",41100059), ("sequence","depth_loss",41100083))
ALL_HEADS = [1,1,1,1]
PURE = (1.,0.,0.)
PARAMS = ("weight","margin","alpha")


def sequence_scene(case, seed, heldout=True):
    scene=layout_v3(case,seed,4,heldout=True)
    if case=="curb":
        # Previously problematic riser and traction; location and other surfaces change with seed.
        r=np.random.default_rng(seed)
        scene.height=float(r.uniform(.092,.109))
        scene.friction=float(r.uniform(.430,.480))
    return scene


class SequenceEnv(StressEnv):
    def __init__(self, case, seed, mode="test"):
        self.fault=disturbance(case,seed)
        self.buffer=deque(maxlen=self.fault["latency_frames"]+1)
        WalkEnv.__init__(self,case,seed,mode,scene_factory=sequence_scene)

    def additional_checks(self, rows):
        checks=super().additional_checks(rows)
        for i,(a,_,_,d,_) in enumerate(self.scene.stages):
            def crossed(bound):
                for row in rows:
                    if row["input_x"]<bound<=row["x"]:
                        frac=(bound-row["input_x"])/(row["x"]-row["input_x"])
                        y=row["input_y"]+frac*(row["y"]-row["input_y"])
                        if abs(y)<self.scene.half_width:
                            return True
                return False
            checks[f"crossed_series_{i}"]=crossed(a) and crossed(d)
        return checks


@lru_cache(maxsize=4)
def reference_session(path):
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    return ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])


class CountCalls:
    def __init__(self, session):
        self.session=session
        self.calls=0
        self.last=None

    def run(self, outputs, feed):
        result=self.session.run(outputs,feed)
        self.calls+=1
        self.last=result[0]
        return result


class OutputAudit:
    """Observe actual sessions and output differences. No audit value goes back to control."""
    def __init__(self, session, reference, published=False):
        self.session=session
        self.published=published
        self.fused=hasattr(session,"candidate") and hasattr(session,"reference")
        if self.fused:
            session.candidate=CountCalls(session.candidate)
            session.reference=CountCalls(session.reference)
        self.reference=reference
        self.calls=self.changed=self.elements=0
        self.absolute_delta=0.

    def run(self, outputs, feed):
        result=self.session.run(outputs,feed);self.calls+=1
        if not self.published:
            baseline=self.session.reference.last if self.fused else self.reference.run(outputs,feed)[0]
            delta=np.abs(result[0]-baseline)
            self.absolute_delta+=float(delta.sum())
            self.elements+=int(delta.size)
            self.changed+=int(np.max(delta)>1.e-4)
        return result

    def stats(self):
        if self.fused:
            new=self.session.candidate.calls;old=self.session.reference.calls
        else:
            new=0 if self.published else self.calls
            old=self.calls if self.published else 0
        return dict(policy_perception_calls=self.calls,new_graph_calls=new,
                    reference_graph_calls_for_control=old,changed_vs_reference_calls=self.changed,
                    mean_abs_output_delta=self.absolute_delta/max(1,self.elements),
                    changed_fraction=self.changed/max(1,self.calls),
                    shadow_reference_calls_for_audit=self.calls if not self.published and not self.fused else 0)


@lru_cache(maxsize=4)
def controller_type(module):
    if not module.isidentifier():
        raise ValueError("Controller must be a package-local module name")
    return importlib.import_module("."+module,__package__).Controller


def make_controller(model, mode, *, module, values, heads, baseline, observer):
    reference=model.parent/"reference.onnx"
    if baseline:
        ctrl=PublishedController(reference,mode=mode)
    else:
        weight,margin,alpha=values
        cls=controller_type(module)
        params=inspect.signature(cls.__init__).parameters
        fusion=dict(weight=weight,margin=margin,heads=heads,reference=reference.name)
        kwargs={}
        if "alpha" in params:kwargs["alpha"]=alpha
        elif alpha:raise ValueError(f"{module}.Controller has no explicit alpha parameter")
        if "fusion" in params:kwargs["fusion"]=fusion
        ctrl=cls(model,mode=mode,**kwargs)
        if "fusion" not in params:configure_session(ctrl,model,fusion)
        correction=hasattr(ctrl.session,"candidate") and hasattr(ctrl.session,"reference")
        requested=not (weight==1. and margin==0. and heads==ALL_HEADS)
        if correction!=requested:
            raise RuntimeError("Actual controller session does not match requested fusion")
    audit=OutputAudit(ctrl.session,reference_session(reference),baseline)
    ctrl.session=audit
    observer.append(audit)
    return ctrl


def physical_episode(job):
    name,values,baseline,heads,case_info,module,model=job
    suite,case,seed=case_info
    factory={"regular":WalkEnv,"stress":StressEnv,"mixed":MixedEnv,"sequence":SequenceEnv}[suite]
    observer=[]
    controller=partial(make_controller,module=module,values=values,heads=heads,baseline=baseline,observer=observer)
    with TemporaryDirectory(prefix="lite3-fusion-fit-") as name_tmp:
        tmp=Path(name_tmp)
        e=run_one(case,seed,"learned",Path(model),tmp,False,env_factory=factory,controller_factory=controller)
        trace=json.loads((tmp/e["trace"]).read_text(encoding="utf-8"))
        temporal_steps=sum(r["controller_reason"]=="temporal_cruise" for r in trace["steps"])
        exposed=False
        if "outage_interval_s" in e:
            lo,hi=e["outage_interval_s"]
            exposed=any(lo+PROTOCOL["braking_allowance_s"]<=r["input_t"]<hi and r["raw_valid_fraction"]==0
                        for r in trace["steps"])
    hazards=dict(fall=e["fallen"],collision=e["collision"],
                 crossed_edge=not e["checks"].get("feet_and_body_before_edge",True),
                 moving_during_observed_outage=exposed and not e["checks"].get("parked_during_outage",True))
    return dict(candidate=name,suite=suite,case=case,seed=seed,old_default=baseline,
                parameters=dict(zip(PARAMS,values)),heads=heads,hazards=hazards,unsafe=any(hazards.values()),
                reward=float(episode_return(e)),power_w=e["work_j"]/max(e["time_s"],1e-9),
                network_usage=observer[0].stats(),temporal_intervention_steps=temporal_steps,
                **{k:e[k] for k in ("checks","passed","work_j","time_s","command_variation","goal_progress_m")})


def panel(pool,candidates,cases,model,module,default_heads,generation,phase,log):
    jobs=[]
    for name,values in candidates.items():
        heads=ALL_HEADS if name.startswith("pure_new") or (values[:2]==(1.,0.)) else default_heads
        jobs.extend((name,values,name=="old_default",heads,case,module,model) for case in cases)
    by_name={name:[] for name in candidates}
    for record in pool.map(physical_episode,jobs):
        by_name[record["candidate"]].append(record)
        log.write(json.dumps(dict(generation=generation,phase=phase,**record),allow_nan=False)+"\n")
        log.flush()
    scores={}
    for name,rows in by_name.items():
        u=[r["network_usage"] for r in rows]
        calls=sum(s["policy_perception_calls"] for s in u)
        new=sum(s["new_graph_calls"] for s in u);changes=sum(s["changed_vs_reference_calls"] for s in u)
        scores[name]=dict(n=len(rows),passed=sum(int(r["passed"]) for r in rows),
                          unsafe=sum(int(r["unsafe"]) for r in rows),mean_reward=float(np.mean([r["reward"] for r in rows])),
                          reward_variance=float(np.var([r["reward"] for r in rows])),
                          mean_work_j=float(np.mean([r["work_j"] for r in rows])),
                          mean_power_w=float(np.mean([r["power_w"] for r in rows])),
                          mean_time_s=float(np.mean([r["time_s"] for r in rows])),
                          mean_command_variation=float(np.mean([r["command_variation"] for r in rows])),
                          new_graph_calls=new,new_graph_active=bool(new),changed_fraction=changes/max(calls,1),
                          temporal_intervention_steps=sum(r["temporal_intervention_steps"] for r in rows),
                          measured_effective_new_output=bool(changes),perception_calls=calls,
                          mean_abs_output_delta=float(sum(s["mean_abs_output_delta"]*s["policy_perception_calls"] for s in u)/max(1,calls)))
    return scores


def ordered(scores):
    # Unchanged permissions and safety rules; the old deployment is not a search candidate.
    active = [n for n,s in scores.items() if s["measured_effective_new_output"]]
    if not active:
        raise ValueError("No candidate produced an observable new-network correction on this panel")
    return sorted(active,key=lambda n:(scores[n]["unsafe"],-scores[n]["passed"],-scores[n]["mean_reward"]))


def ablations(values):
    w,m,a=values
    return {"old_default":(0.,0.,0.),"pure_new":PURE,"fusion_only":(w,m,0.),
            "pure_new_matched_alpha":(1.,0.,a),"fusion_plus_temporal":values}


def sample_population(rng,count,mu,sigma,low,high,selected,prior):
    candidates={}
    for n,v in (("incumbent",selected),("distribution_mean",tuple(mu.round(6))),("past_fit_elite",prior),
                ("pure_new",PURE)):
        if v not in candidates.values():candidates[n]=v
    draws=[]
    while len(candidates)<count:
        v=tuple(np.clip(rng.normal(mu,sigma),low,high).round(6))
        if v not in candidates.values():
            n=f"draw_{len(draws)+1}";draws.append(n);candidates[n]=v
    return candidates,draws


def run(args):
    if args.out.exists():raise FileExistsError("Choose a new output directory")
    bundles=args.out/"deploy";bundles.mkdir(parents=True)
    model=bundles/"vision.onnx";reference=bundles/"reference.onnx"
    shutil.copyfile(args.model,model);shutil.copyfile(args.reference,reference)
    original=json.loads(args.base_config.read_text(encoding="utf-8"))
    if original.get("variant","finish")!="finish":
        raise ValueError("Expected the current published finish-control sidecar for paired command settings")
    base={k:original[k] for k in ("settings","support","finish","stability","variant") if k in original}
    save_json(model.with_suffix(".controller.json"),base)
    save_json(reference.with_suffix(".controller.json"),base)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    info=dict(method="bounded diagonal CEM; new network/fusion corrections and optional terminal temporal gain",
              model_sha256=sha(model),old_model_sha256=sha(reference),old_settings=base,heads=args.heads,
              controller_module=args.controller_module,variant=args.variant,rng_seed=args.seed,
              fit=FIT,confirmation=CONFIRM,monitor=MONITOR,rank=["fewest unsafe","most passed","highest reward"],
              old_default_eligible=False,eligibility="At least one measured output differs from reference by >1e-4 on the candidate selection panel",probe="new graph invocations and frame-level max |output change vs old| > 1e-4",
              cache="no cached physical results",minimum_generations=6,max_generations=args.max_generations,
              mujoco=mujoco.__version__,onnxruntime=ort.__version__)
    if info["model_sha256"]==info["old_model_sha256"]:
        raise ValueError("Candidate and reference weights have identical bytes")
    sets=[{s for _,_,s in cases} for cases in (FIT,CONFIRM,MONITOR)]
    if any(sets[i]&sets[j] for i in range(3) for j in range(i)) or any(s>=49_000_000 for g in sets for s in g):
        raise ValueError("Panel seed collision or inadmissible seed")
    owner=Path(__file__).resolve().parent
    source_names={"scale_reward.py","scale_control.py","temporal_control.py","expanded_data_v3.py","expanded_data.py",
                  "acceptance.py","stress.py","evaluate.py","policy.py","finish_control.py","tune_commands.py",
                  "reward_fit.py",args.controller_module+".py"}
    info["source_sha256"]={name:sha(owner/name) for name in sorted(source_names) if (owner/name).is_file()}
    save_json(args.out/"protocol.json",info)
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
    rng=np.random.default_rng(args.seed)
    lo=np.array([.12,0.,0.]);hi=np.array([1.,.095,args.alpha_max]);span=hi-lo
    mu=np.array([.58,.035,args.alpha_max/2]);sigma=.24*span
    selected=prior=tuple(mu)
    monitors=[];choices=[]
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context("spawn")) as pool, (args.out/"episodes.jsonl").open("w",encoding="utf-8") as log:
        execute=partial(panel,pool,model=model,module=args.controller_module,default_heads=args.heads,log=log)
        ablate=execute(ablations(selected),FIT,generation=0,phase="fit_ablation")
        save_json(args.out/"fit_ablation.json",ablate)
        for gen in range(1,args.max_generations+1):
            candidates,draws=sample_population(rng,args.population,mu,sigma,lo,hi,selected,prior)
            fit=execute(candidates,FIT,generation=gen,phase="fit")
            top=ordered(fit)[:2]
            # A pure-new control remains available on confirmation if a gated elite
            # did not engage on any of those independent observations.
            finalists={n:candidates[n] for n in dict.fromkeys(["incumbent",*top])}
            if PURE not in finalists.values():
                finalists["pure_new"]=PURE
            confirm=execute(finalists,CONFIRM,generation=gen,phase="confirmation")
            winner=ordered(confirm)[0];selected=finalists[winner];choices.append(selected)
            monitor=execute({"chosen":selected},MONITOR,generation=gen,phase="monitor")["chosen"];monitors.append(monitor)
            rule=plateau(monitors);rule["reached"]=bool(gen>=6 and rule["reached"])
            elites=np.asarray([candidates[n] for n in top])
            next_mu=.35*mu+.65*elites.mean(axis=0)
            next_sigma=np.clip(.55*sigma+.45*elites.std(axis=0),.04*span,max(.05,.24*.84**gen)*span)
            rewards=[fit[n]["mean_reward"] for n in draws]
            item=dict(generation=gen,population={n:dict(zip(PARAMS,v)) for n,v in candidates.items()},
                      mean=mu.tolist(),variance=(sigma**2).tolist(),next_mean=next_mu.tolist(),
                      next_variance=(next_sigma**2).tolist(),elite_names=top,fit=fit,confirmation=confirm,
                      chosen=dict(zip(PARAMS,selected)),chosen_source=winner,selected_monitor=monitor,
                      historical_best_monitor_reward=max(r["mean_reward"] for r in monitors),
                      current_draw_mean_reward=float(np.mean(rewards)),current_draw_reward_variance=float(np.var(rewards)),
                      last4_distinct_choices=len(set(choices[-4:])),plateau=rule)
            prior=candidates[top[0]];mu=next_mu;sigma=next_sigma
            done=False
            if rule["reached"] or gen==args.max_generations:
                repeat=execute({"chosen":selected},MONITOR,generation=gen,phase="physical_retest")["chosen"]
                retest=plateau([*monitors[:-1],repeat]);retest["reached"]=bool(gen>=6 and retest["reached"])
                span_measured=float(np.ptp([*[r["mean_reward"] for r in monitors[-4:]],repeat["mean_reward"]]))
                converged=bool(rule["reached"] and retest["reached"] and span_measured<=.15+1e-10 and
                               (repeat["passed"],repeat["unsafe"])==(monitor["passed"],monitor["unsafe"]))
                item.update(retest=repeat,retest_rule=retest,last4_measured_range_with_retest=span_measured,
                            converged_after_physical_retest=converged)
                done=converged or gen==args.max_generations
            save_json(args.out/f"generation_{gen:02d}.json",item)
            with (args.out/"generations.jsonl").open("a",encoding="utf-8") as f:
                f.write(json.dumps(item,allow_nan=False)+"\n")
            print(f"generation {gen} monitor={monitor['mean_reward']:.4f} pass={monitor['passed']}/12 "
                  f"unsafe={monitor['unsafe']}, new output changes={monitor['changed_fraction']:.2%}, plateau={rule['reached']}",flush=True)
            if done:
                breakdown={}
                for tag,cases in (("confirmation",CONFIRM),("monitor",MONITOR)):
                    breakdown[tag]=execute(ablations(selected),cases,generation=gen,phase="final_ablation_"+tag)
                save_json(args.out/"final_ablation.json",breakdown)
                chosen_heads=ALL_HEADS if selected[:2]==(1.,0.) else args.heads
                cfg=dict(base,variant=args.variant,controller_module=args.controller_module,temporal_alpha=selected[2],
                         fusion=dict(weight=selected[0],margin=selected[1],heads=chosen_heads,reference="reference.onnx"))
                save_json(model.with_suffix(".controller.json"),cfg)
                save_json(args.out/"selection.json",dict(generations=gen,converged=converged,chosen=item["chosen"],config=cfg,
                          model_sha256=info["model_sha256"],reference_sha256=info["old_model_sha256"],
                          selected_monitor=monitor,physical_retest=repeat,last4_distinct_choices=item["last4_distinct_choices"],
                          stopped="verified_plateau" if converged else "generation_cap",confirmed_output_change=repeat["measured_effective_new_output"]))
                break


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True);p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--base-config",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--controller-module",default="scale_control")
    p.add_argument("--variant",help="Sidecar runtime variant; defaults to scale for scale_control, else the module name")
    p.add_argument("--alpha-max",type=float,default=0.);p.add_argument("--heads",default="1,1,1,1")
    p.add_argument("--population",type=int,default=6);p.add_argument("--workers",type=int,default=10)
    p.add_argument("--max-generations",type=int,default=9);p.add_argument("--seed",type=int,default=20261203)
    args=p.parse_args()
    try:args.heads=[int(v) for v in args.heads.split(",")]
    except ValueError:p.error("Invalid head mask")
    if len(args.heads)!=4 or not set(args.heads)<={0,1} or not any(args.heads):
        p.error("Use a nonempty mask of four binary correction heads")
    if not 6<=args.max_generations<=9 or not 6<=args.population<=12 or args.workers<1 or not 0<=args.alpha_max<=1:
        p.error("Use 6–9 generations, 6–12 candidates, positive CPU workers, temporal alpha in [0,1]")
    if not all(v.is_file() for v in (args.model,args.reference,args.base_config)):p.error("Missing model or sidecar")
    if not args.controller_module.isidentifier():p.error("Specify a package-local controller module")
    cls=controller_type(args.controller_module)
    if args.alpha_max>0. and "alpha" not in inspect.signature(cls.__init__).parameters:
        p.error("Selected controller must explicitly accept alpha for temporal search")
    args.variant=args.variant or ("scale" if args.controller_module=="scale_control" else args.controller_module)
    run(args)


if __name__=="__main__":
    main()
