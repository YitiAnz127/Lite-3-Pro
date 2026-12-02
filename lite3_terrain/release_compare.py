"""Compare full fixed-panel rounds within each OS and combine only matching dual-OS strategies.

Examples: python -m lite3_terrain.release_compare host --baseline windows/baseline/report.json
--candidates windows/c1/report.json windows/c2/report.json --affected affected.json --out windows/rounds
Then: ... cross --hosts windows/rounds/summary.json linux/rounds/summary.json --out paired_hosts.json
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .acceptance import PANELS, compare, digest_value, json_file


MEASURES = ("time_s", "work_j", "command_variation", "reward", "goal_progress_m")
TOL = 1e-9


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def key(e):
    return (e["suite"], e["layout"], e["seed"])


def keytext(k):
    return "/".join(map(str, k))


EXPECTED = {(panel, layout, s) for panel, (seeds, layouts) in PANELS.items()
            for s in seeds for layout in layouts}


def indexed(report):
    rows = {key(e): e for e in report["episodes"]}
    if set(rows) != EXPECTED or len(rows) != len(report["episodes"]):
        raise ValueError("Expected all 74 unique frozen trials")
    return rows


def motion(trace):
    return np.asarray([[r["vx_command"], r["wz_command"], r["lift_command_m"]] for r in trace["steps"]],
                      dtype=np.float64)


def totals(rows):
    return dict(n=len(rows), passed=sum(r["passed"] for r in rows), unsafe=sum(r["unsafe"] for r in rows),
                falls=sum(r["fallen"] for r in rows), collisions=sum(r["collision"] for r in rows),
                total={f:sum(r[f] for r in rows) for f in MEASURES})


def paired(a, b, included):
    aa = [a[k] for k in sorted(included)]
    bb = [b[k] for k in sorted(included)]
    both = [k for k in included if a[k]["passed"] and b[k]["passed"]]
    def delta(keys):
        if not keys:
            return None
        return {k:float(np.mean([b[j][k]-a[j][k] for j in keys])) for k in MEASURES}
    return dict(reference=totals(aa), candidate=totals(bb), both_pass=len(both),
                improved=[keytext(k) for k in sorted(included) if b[k]["passed"] and not a[k]["passed"]],
                regressed=[keytext(k) for k in sorted(included) if a[k]["passed"] and not b[k]["passed"]],
                mean_delta_all=delta(included), mean_delta_common_pass=delta(both))


def observed_changes(a, b, a_root, b_root, use_traces):
    changed = set()
    for k in a:
        if use_traces:
            trace_a = read(a_root/a[k]["trace"])
            trace_b = read(b_root/b[k]["trace"])
            for trace, result in ((trace_a,a[k]),(trace_b,b[k])):
                if trace["result"] != result:
                    raise ValueError(f"Trace and report differ in {k}")
            x,y = motion(trace_a),motion(trace_b)
            if x.shape != y.shape or not np.allclose(x,y,atol=TOL,rtol=0.):
                changed.add(k)
        elif (any(a[k][m]!=b[k][m] for m in ("checks","hazards","passed"))
              or any(abs(a[k][m]-b[k][m])>TOL for m in MEASURES)):
            changed.add(k)
    return changed


def simple_signature(r, source_root):
    f = r["policy_fingerprint"]
    signature = {k:f[k] for k in ("module","model","controller_configuration")}
    # Verify the actual imported policy files, excluding unrelated evaluator and training
    # scripts copied into one package. If the matching source is unavailable, require
    # equality of the entire archived package, which provides a stronger fallback.
    stored = f["python_files"]
    todo = [f["module"]+".py"]
    used = {}
    while todo:
        name = todo.pop()
        if name in used:
            continue
        file = source_root/name
        if not file.is_file() or name not in stored:
            used = stored
            break
        raw = file.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=stored[name]:
            used = stored
            break
        used[name] = stored[name]
        for node in ast.walk(ast.parse(raw.decode("utf-8-sig"))):
            if isinstance(node,ast.ImportFrom) and node.level==1:
                candidates = [node.module] if node.module else [i.name for i in node.names]
                for dependency in candidates:
                    target = dependency.replace(".","/")+".py"
                    if target in stored:
                        todo.append(target)
            if isinstance(node,ast.Import):
                for spec in node.names:
                    if spec.name.startswith("lite3_terrain."):
                        target=spec.name.split(".",1)[1].replace(".","/")+".py"
                        if target in stored:
                            todo.append(target)
    signature["policy_source_hashes"] = dict(sorted(used.items()))
    return signature


def host(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    baseline = read(args.baseline)
    osname = baseline["platform"]["system"].lower()
    focus = {key(r) for r in read(args.affected)[osname]}
    if not focus <= EXPECTED:
        raise ValueError("An affected trial falls outside the frozen 74")
    candidates=[read(p) for p in args.candidates]
    if len({r["policy"] for r in [baseline,*candidates]})!=len(candidates)+1:
        raise ValueError("Each report needs a distinct policy label")
    args.out.mkdir(parents=True)
    a=indexed(baseline)
    out=dict(host=osname,platform=baseline["platform"],protocol=baseline["protocol"],
             focus=sorted(map(keytext,focus)),reference_name=baseline["policy"],reference=totals(list(a.values())),
             reference_signature=simple_signature(baseline,args.source_root),candidates={})
    for n,(r,path) in enumerate(zip(candidates,args.candidates)):
        # The original comparison checks every criterion, same-host runtime, and
        # per-episode terrain/sensor digest before this module reads outcomes.
        official=args.out/f"paired_{n+1:02d}.json"
        compare(SimpleNamespace(reports=[args.baseline,path],out=official))
        b=indexed(r)
        changed=observed_changes(a,b,args.baseline.parent,path.parent,not args.summary_only)
        all_stats=paired(a,b,EXPECTED)
        target=all_stats["candidate"]
        out["candidates"][r["policy"]]=dict(signature=simple_signature(r,args.source_root),official_pair=official.name,
              all=all_stats,eligible=target["passed"]==74 and target["falls"]==0
              and target["collisions"]==0 and target["unsafe"]==0,
              by_panel={p:paired(a,b,{k for k in EXPECTED if k[0]==p}) for p in PANELS},
              baseline_brace_focus=paired(a,b,focus),observed_changed=paired(a,b,changed),
              observed_changed_keys=sorted(map(keytext,changed)),
              observed_outside_focus=sorted(map(keytext,changed-focus)),
              observed_definition="changed actual velocity/yaw/lift trace or number of decisions"
                                  if not args.summary_only else "changed endpoint measures or checks; traces not compared",
              focus_episode_values=[dict(episode=keytext(k),
                reference={v:a[k][v] for v in ("passed","fallen","collision",*MEASURES)},
                candidate={v:b[k][v] for v in ("passed","fallen","collision",*MEASURES)}) for k in sorted(focus)])
    json_file(args.out/"summary.json",out)
    print(f"Verified {len(candidates)} complete 74-trial comparisons on {osname}")


def cross(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    inputs=[read(p) for p in args.hosts]
    h={r["host"]:r for r in inputs}
    if set(h)!={"windows","linux"} or len(inputs)!=2:
        raise ValueError("Supply one Windows and one Linux summary")
    w,l=h["windows"],h["linux"]
    if w["protocol"]!=l["protocol"] or w["reference_signature"]!=l["reference_signature"]:
        raise ValueError("Protocol/model/configuration mismatch between hosts")
    if set(w["candidates"])!=set(l["candidates"]):
        raise ValueError("Both OSes require the same candidate labels")
    out={"platforms":{os:r["platform"] for os,r in h.items()},"reference":w["reference_name"],
         "candidates":{},"pareto_front":[]}
    vectors={}
    for name in w["candidates"]:
        if w["candidates"][name]["signature"]!=l["candidates"][name]["signature"]:
            raise ValueError(f"Candidate weights, module name or settings differ for {name}")
        entries={os:r["candidates"][name] for os,r in h.items()}
        qualifies=all(r["eligible"] for r in entries.values())
        out["candidates"][name]={"both_hosts_74_safe":qualifies,
              "hosts":{os:{k:r[k] for k in ("all","baseline_brace_focus","observed_changed",
                                             "observed_outside_focus","by_panel")} for os,r in entries.items()}}
        if qualifies:
            # Fixed comparison subsets across candidates. Do not rank by each
            # candidate's different set of trajectories whose commands changed.
            vectors[name]=np.array([entries[os][group]["mean_delta_common_pass"][metric]
                                    for os in ("windows","linux")
                                    for group in ("all","baseline_brace_focus")
                                    for metric in ("time_s","work_j","command_variation")])
    for name,v in vectors.items():
        dominated_by=[n for n,b in vectors.items() if n!=name and np.all(b<=v+TOL) and np.any(b<v-TOL)]
        out["candidates"][name]["dominated_by"]=dominated_by
        if not dominated_by:
            out["pareto_front"].append(name)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    json_file(args.out,out)
    print("Both-platform complete, safe candidates:",", ".join(vectors) or "none")
    print("Non-dominated on time, absolute work, and command variation:",", ".join(out["pareto_front"]) or "none")


def audit_replay(args):
    """Audit historical reproduction. This output never substitutes for official host pairing."""
    if args.out.exists():
        raise FileExistsError(args.out)
    arch,new=read(args.archived),read(args.replay)
    a,b=indexed(arch),indexed(new)
    if arch["platform"]!=new["platform"]:
        raise ValueError("Historical equivalence must be checked on identical runtimes")
    for field in ("version","criteria","panels"):
        if arch["protocol"][field]!=new["protocol"][field]:
            raise ValueError(f"Changed historical protocol field {field}")
    if arch["policy_fingerprint"]["model"]!=new["policy_fingerprint"]["model"]:
        raise ValueError("Changed ONNX weights")
    old_hash=arch["protocol"]["implementation"]
    new_hash=new["protocol"]["implementation"]
    changed=[k for k in sorted(set(old_hash)|set(new_hash)) if old_hash.get(k)!=new_hash.get(k)]
    if set(changed)-{"evaluate.py"}:
        raise ValueError(f"Changes outside the verified default loader: {changed}")
    flags_same=all(a[k][f]==b[k][f] for k in EXPECTED
                   for f in ("scenario_sha256","checks","hazards","passed","fallen","collision","unsafe"))
    max_delta={m:max(abs(b[k][m]-a[k][m]) for k in EXPECTED) for m in (*MEASURES,"actual_distance_m")}
    result=dict(platform=new["platform"],model_sha256=new["policy_fingerprint"]["model"],
             implementation_differences={k:[old_hash.get(k),new_hash.get(k)] for k in changed},
             geometry_and_all_flags_identical=flags_same,n=len(a),max_abs_delta=max_delta,
             all_reported_measures_exact=flags_same and all(x==0 for x in max_delta.values()),
             archive_panels=arch["panels"],replay_panels=new["panels"])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    json_file(args.out,result)
    print("Historical replay measurements and flags exact:",result["all_reported_measures_exact"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="command",required=True)
    q=commands.add_parser("host")
    q.add_argument("--baseline",type=Path,required=True)
    q.add_argument("--candidates",type=Path,nargs="+",required=True)
    q.add_argument("--source-root",type=Path,default=Path(__file__).resolve().parent,help="Frozen policy code used to verify module dependencies")
    q.add_argument("--affected",type=Path,default=Path("affected.json"))
    q.add_argument("--summary-only",action="store_true",help="Use report metrics only; raw action changes cannot be established")
    q.add_argument("--out",type=Path,required=True)
    q=commands.add_parser("cross")
    q.add_argument("--hosts",type=Path,nargs=2,required=True)
    q.add_argument("--out",type=Path,required=True)
    q=commands.add_parser("audit-replay")
    q.add_argument("--archived",type=Path,required=True)
    q.add_argument("--replay",type=Path,required=True)
    q.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    {"host":host,"cross":cross,"audit-replay":audit_replay}[a.command](a)
