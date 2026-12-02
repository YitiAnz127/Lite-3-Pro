"""Bounded cross-entropy search on true physical episode reward for Lite3 command parameters."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import mujoco
import onnxruntime

from .env import WalkEnv
from .evaluate import PROTOCOL, run_one
from .policy import Controller, CommandSettings
from .stress import StressEnv, STRESS_CASES
from .tune_commands import episode_return


NAMES = tuple(asdict(CommandSettings()))
LOW = np.array([.22,.72,.24,.32])
HIGH = np.array([.46,1.28,.36,.43])
SPAN = HIGH-LOW
FIT = [("stress",case,7200013) for case in STRESS_CASES] + [
    ("regular","indoor",7200037),("regular","sidewalk",7200037)]
CONFIRM = [("stress",case,7250051) for case in STRESS_CASES] + [
    ("regular","indoor",7250087),("regular","sidewalk",7250087)]
MONITOR = [("stress",case,s) for s in (7300007,7300043) for case in STRESS_CASES]


def vector(values):
    return tuple(round(float(v),6) for v in values)


def to_settings(v):
    return dict(zip(NAMES,v))


def episode(job):
    candidate,vector_value,entry,model,variant,strength = job
    suite,case,seed=entry
    settings=CommandSettings(**to_settings(vector_value))
    constructor=partial(Controller,settings=settings)
    if variant=="stable":
        from .stable_control import StableController
        constructor=partial(StableController,settings=settings,stability=strength)
    with TemporaryDirectory(prefix="lite3_reward_") as tmp:
        root=Path(tmp)
        result=run_one(case,seed,"learned",model,root,False,
                       env_factory=StressEnv if suite=="stress" else WalkEnv,
                       controller_factory=constructor)
        # Distinguish an unobserved outage on an already terminated run from unsafe motion
        # during a measured outage. This matches the frozen acceptance protocol.
        exposed=False
        if case=="depth_loss":
            lo,hi=result["outage_interval_s"]
            rows=json.loads((root/result["trace"]).read_text(encoding="utf-8"))["steps"]
            exposed=any(lo+PROTOCOL["braking_allowance_s"]<=r["input_t"]<hi and
                        r["raw_valid_fraction"]==0. for r in rows)
    hazards=dict(fallen=result["fallen"],collision=result["collision"],
                 crossed_edge=not result["checks"].get("feet_and_body_before_edge",True),
                 moving_during_observed_outage=exposed and not result["checks"].get("parked_during_outage",True))
    return dict(candidate=candidate,suite=suite,case=case,seed=seed,settings=to_settings(vector_value),
                reward=float(episode_return(result)),unsafe=any(hazards.values()),hazards=hazards,
                **{k:result[k] for k in ("passed","checks","work_j","time_s","goal_progress_m","command_variation")})


def panel(pool, settings, cases, context, gen, stage, log):
    jobs=[(name,values,case,*context) for name,values in settings.items() for case in cases]
    grouped={n:[] for n in settings}
    for row in pool.map(episode,jobs):
        grouped[row["candidate"]].append(row)
        log.write(json.dumps(dict(generation=gen,panel=stage,**row),allow_nan=False)+"\n")
        log.flush()
    return {n:{"episodes":len(v),"unsafe":sum(int(e["unsafe"]) for e in v),
               "passed":sum(int(e["passed"]) for e in v),
               "mean_reward":float(np.mean([e["reward"] for e in v])),
               "std_episode_reward":float(np.std([e["reward"] for e in v]))} for n,v in grouped.items()}


def ranking(scores):
    return sorted(scores,key=lambda n:(scores[n]["unsafe"],-scores[n]["passed"],-scores[n]["mean_reward"]))


def population(rng,n,mu,sigma,initial,incumbent,prior_elite):
    candidates={}
    for name,values in (("incumbent",incumbent),("initial",initial),
                        ("distribution_mean",vector(mu)),("prior_fit_elite",prior_elite)):
        if values not in candidates.values():
            candidates[name]=values
    exploratory=[]
    while len(candidates)<n:
        sample=vector(np.clip(rng.normal(mu,sigma),LOW,HIGH))
        if sample not in candidates.values():
            name=f"draw_{len(exploratory)+1:02d}"
            candidates[name]=sample
            exploratory.append(name)
    return candidates, exploratory


def plateau(monitors):
    rewards=np.array([m["mean_reward"] for m in monitors])
    last=monitors[-4:]
    gains=np.diff(np.maximum.accumulate(rewards))[-3:]
    span=float(np.ptp(rewards[-4:]))
    fixed_counts=len({(m["unsafe"],m["passed"]) for m in last})==1
    return dict(reached=bool(len(monitors)>=5 and fixed_counts and span<=.15+1e-10 and np.all(gains<.05-1e-10)),
                generations=len(monitors),last4_measured_range=span,last4_counts_identical=fixed_counts,
                last3_best_reward_improvements=gains.tolist())


def save_json(path,info):
    buffer=path.with_suffix(".writing")
    buffer.write_text(json.dumps(info,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(buffer,path)


def run(args):
    model=args.model.resolve()
    initial=vector(asdict(CommandSettings.for_model(model)).values())
    context=(str(model),args.controller,args.stability)
    info=dict(model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),parameters=NAMES,
              parameter_bounds=list(zip(LOW.tolist(),HIGH.tolist())),initial=to_settings(initial),
              variant=args.controller,stability=args.stability,mujoco=mujoco.__version__,
              onnxruntime=onnxruntime.__version__,fit=FIT,confirmation=CONFIRM,monitor=MONITOR,
              rng_seed=args.seed,population=args.population,max_generations=args.max_generations,
              ranking=["fewest unsafe","most passed","highest mean reward"],
              monitor_used_for="Plateau and fresh final verification only",
              evaluation="All episode measurements are fresh; no cached episode scores.")
    cfg=model.with_suffix(".controller.json")
    info["initial_sidecar_sha256"]=hashlib.sha256(cfg.read_bytes()).hexdigest() if cfg.is_file() else None
    owner=Path(__file__).resolve().parent
    sources=["policy.py","avoidance.py","evaluate.py","stress.py","robot.py","tune_commands.py","reward_fit.py"]
    if args.controller=="stable":
        sources.append("stable_control.py")
    info["source_sha256"]={p:hashlib.sha256((owner/p).read_bytes()).hexdigest() for p in sources}
    if len(set(s for panelset in (FIT,CONFIRM,MONITOR) for _,_,s in panelset))!=6:
        raise RuntimeError("Training, selection and independent monitoring seeds must be disjoint")
    args.out.mkdir(parents=True,exist_ok=False)
    save_json(args.out/"protocol.json",info)
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[k]="1"
    rng=np.random.default_rng(args.seed)
    mu=np.array(initial); sigma=.20*SPAN
    incumbent=prior_elite=initial
    history=[]; monitors=[]
    ctx=multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers,mp_context=ctx) as pool, (args.out/"episodes.jsonl").open("w",encoding="utf-8") as log:
        if args.smoke:
            small=panel(pool,{"initial":initial},[FIT[0],FIT[-1]],context,0,"smoke",log)
            save_json(args.out/"smoke.json",small)
            print("Smoke only",small,flush=True)
            return
        with (args.out/"generations.jsonl").open("w",encoding="utf-8") as curve:
            for gen in range(1,args.max_generations+1):
                candidates,draws=population(rng,args.population,mu,sigma,initial,incumbent,prior_elite)
                fit=panel(pool,candidates,FIT,context,gen,"fit",log)
                top=ranking(fit)[:2]
                finalists={name:candidates[name] for name in dict.fromkeys(["incumbent",*top])}
                confirm=panel(pool,finalists,CONFIRM,context,gen,"confirmation",log)
                winner=ranking(confirm)[0]
                chosen=finalists[winner]
                monitor=panel(pool,{"chosen":chosen},MONITOR,context,gen,"monitor",log)["chosen"]
                monitors.append(monitor)
                rule=plateau(monitors)
                elites=np.asarray([candidates[n] for n in top])
                next_mu=.35*mu+.65*elites.mean(axis=0)
                max_sigma=max(.04,.20*.84**gen)*SPAN
                next_sigma=np.clip(.55*sigma+.45*elites.std(axis=0),.035*SPAN,max_sigma)
                exploration=[fit[n]["mean_reward"] for n in draws]
                item=dict(generation=gen,distribution_mean=to_settings(mu),distribution_variance=to_settings(sigma**2),
                          sampled_candidates={n:to_settings(v) for n,v in candidates.items()},
                          fit=fit,fit_elites=top,confirmation=confirm,chosen_source=winner,chosen=to_settings(chosen),
                          current_draw_count=len(draws),current_draw_mean_reward=float(np.mean(exploration)),
                          current_draw_reward_variance=float(np.var(exploration)),current_draw_return_range=list(map(float,[min(exploration),max(exploration)])),
                          selected_monitor=monitor,historical_best_monitor_reward=float(max(m["mean_reward"] for m in monitors)),
                          last4_distinct_selected=len({tuple(row["chosen"].values()) for row in history[-3:]}|{chosen}),
                          elite_mean=to_settings(elites.mean(axis=0)),elite_variance=to_settings(elites.var(axis=0)),
                          next_mean=to_settings(next_mu),next_variance=to_settings(next_sigma**2),plateau=rule)
                incumbent=chosen;prior_elite=candidates[top[0]];mu=next_mu;sigma=next_sigma
                if rule["reached"] or gen==args.max_generations:
                    repeat=panel(pool,{"chosen":chosen},MONITOR,context,gen,"physical_retest",log)["chosen"]
                    retest_rule=plateau([*monitors[:-1],repeat])
                    same_counts=(repeat["passed"],repeat["unsafe"])==(monitor["passed"],monitor["unsafe"])
                    combined_range=np.ptp([*[m["mean_reward"] for m in monitors[-4:]],repeat["mean_reward"]])
                    converged=bool(rule["reached"] and retest_rule["reached"] and same_counts and combined_range<=.15+1e-10)
                    item.update(physical_retest=repeat,retest_plateau=retest_rule,
                                last4_range_including_retest=float(combined_range),converged_after_retest=converged)
                else:
                    converged=False
                history.append(item)
                curve.write(json.dumps(item,allow_nan=False)+"\n");curve.flush()
                print(f"generation {gen}: monitor {monitor['mean_reward']:.4f}, passes {monitor['passed']}/12, "
                      f"unsafe {monitor['unsafe']}, draw mean {item['current_draw_mean_reward']:.4f}, "
                      f"last-4 range {rule['last4_measured_range']:.4f}, confirmed plateau={converged}",flush=True)
                if converged or gen==args.max_generations:
                    result=dict(method="bounded diagonal CEM",settings=to_settings(chosen),variant=args.controller,
                                stability=args.stability,model_sha256=info["model_sha256"],generations=gen,
                                stopped="verified_plateau" if converged else "generation_limit_without_verified_plateau",
                                converged=converged,final_monitor=monitor,physical_retest=repeat,
                                historical_best_monitor_reward=item["historical_best_monitor_reward"],
                                last4_distinct_selected=item["last4_distinct_selected"],plateau=rule)
                    save_json(args.out/"selection.json",result)
                    save_json(args.out/(model.stem+".controller.json"),
                              dict(settings=result["settings"],selected=f"cem_generation_{gen}",variant=args.controller,
                                   stability=args.stability))
                    break


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--controller",choices=("original","stable"),default="original")
    p.add_argument("--stability",type=float,default=1.,help="Fixed stable controller gain; not a search parameter")
    p.add_argument("--workers",type=int,default=10);p.add_argument("--population",type=int,default=6)
    p.add_argument("--max-generations",type=int,default=9);p.add_argument("--seed",type=int,default=20261202)
    p.add_argument("--smoke",action="store_true",help="Two real development episodes; no search or selection")
    args=p.parse_args()
    if not args.model.is_file() or not 0<=args.stability<=1 or args.workers<1:
        p.error("Invalid model, worker count or fixed stability gain")
    if not 8<=args.max_generations<=10 or not 6<=args.population<=12:
        p.error("Set an 8–10 generation ceiling and 6–12 candidates; verified plateaus may stop from generation 5")
    run(args)


if __name__=="__main__":
    main()
