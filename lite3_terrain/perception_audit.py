"""Evaluate three frozen ONNX perception models on exactly the same expanded test frames (CPU)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


HEADS = ("free", "lift", "drop", "person")
CASES = ("indoor", "threshold", "sidewalk", "ramp", "curb", "pedestrian", "edge", "depth_loss")
VARIANTS = ("basic", "challenging", "sequential")
AUGMENTATIONS = ("native", "occlusion", "depth_noise", "occlusion_and_depth_noise")
COMPONENTS = ("core", "safety", "reference", "consistency", "loss", "weighted_mae")
COEFFICIENTS = {"core": 1., "safety": .35, "reference": .20, "consistency": .15}
RISK_LABEL_THRESHOLD = .55
RISK_PREDICTION_THRESHOLD = .30


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sector_visibility(depth):
    """NumPy equivalent of PyTorch adaptive_avg_pool2d(valid, (1,5))."""
    width = depth.shape[2]
    valid = depth > 0
    # For 24 columns the windows are [0,5), [4,10), [9,15), [14,20), [19,24).
    blocks = [valid[:, :, i*width//5:((i+1)*width+4)//5].mean(axis=(1,2), dtype=np.float32)
              for i in range(5)]
    return np.stack(blocks, axis=1)[:,None,:]


def frame_metrics(depth, target, prediction, clean_prediction):
    """Per-frame scalar means, then per-head counts. Weights are not renormalized."""
    error = prediction - target
    importance = np.concatenate((1+2.5*(1-target[:,:1]), 1+3*target[:,1:]), axis=1)
    core = (importance*np.square(error)).mean(axis=(1,2))
    loss_safety = (target[:,2:]*np.square(np.maximum(-error[:,2:],0.))).mean(axis=(1,2))
    ref = (importance*np.square(clean_prediction-target)).mean(axis=(1,2))
    consistent = (sector_visibility(depth)*np.square(prediction-clean_prediction)).mean(axis=(1,2))
    loss = core+.35*loss_safety+.20*ref+.15*consistent
    weighted_mae = (importance*np.abs(error)).mean(axis=(1,2))
    danger = target[:,2:] >= RISK_LABEL_THRESHOLD
    misses = danger & (prediction[:,2:] < RISK_PREDICTION_THRESHOLD)
    return (np.column_stack((core,loss_safety,ref,consistent,loss,weighted_mae)),
            danger.sum(axis=2), misses.sum(axis=2))


def summarise(scores, danger, misses, ids):
    n = len(ids)
    if not n:
        return None
    means = scores[ids].mean(axis=0,dtype=np.float64)
    den = danger[ids].sum(axis=0)
    num = misses[ids].sum(axis=0)
    def rate(a,b):
        return {"missed":int(a),"high_risk":int(b),"miss_rate":float(a/b) if b else None}
    return {"n_frames":n, **{k:float(v) for k,v in zip(COMPONENTS, means)},
            "risk":{"drop":rate(num[0],den[0]), "person":rate(num[1],den[1]),
                    "combined":rate(num.sum(),den.sum())}}


def groups(data, n):
    all_ids = np.arange(n)
    out = {"all":{"all":all_ids}}
    for name,labels in (("case_id",CASES),("variant",VARIANTS),("aug_kind",AUGMENTATIONS)):
        if name in data:
            field = data[name]
            if field.shape!=(n,) or not np.issubdtype(field.dtype, np.integer):
                raise ValueError(f"Invalid group field {name}")
            if np.any(field<0) or np.any(field>=len(labels)):
                raise ValueError(f"Unknown {name} code")
            out[name] = {label:np.flatnonzero(field==i) for i,label in enumerate(labels)}
    if "variant" in data and "aug_kind" in data:
        out["variant_by_augmentation"]={
            v+"/"+a:np.flatnonzero((data["variant"]==vi)&(data["aug_kind"]==ai))
            for vi,v in enumerate(VARIANTS) for ai,a in enumerate(AUGMENTATIONS)}
    # Native includes the camera's usual missing pixels. These empirical coverages
    # describe the stored frame itself and do not claim a cause for each missing ray.
    vis = (data["depth"]>0).mean(axis=(1,2))
    out["observed_valid_fraction"] = {
        "zero":np.flatnonzero(vis==0.), "0_to_0.5":np.flatnonzero((vis>0.)&(vis<.5)),
        "0.5_to_0.75":np.flatnonzero((vis>=.5)&(vis<.75)), "0.75_to_1":np.flatnonzero(vis>=.75)}
    return out


def infer(session, depth, angles):
    result = session.run(None, {"depth":np.ascontiguousarray(depth,np.float32),
                                "angles":np.ascontiguousarray(angles,np.float32)})[0]
    if result.shape!=(len(depth),4,5) or not np.isfinite(result).all():
        raise ValueError("Invalid four-head terrain prediction")
    return result


def model_report(session, data, masks, batch):
    n=len(data["depth"])
    scores=np.empty((n,len(COMPONENTS)),np.float32)
    danger=np.empty((n,2),np.int16)
    misses=np.empty_like(danger)
    for start in range(0,n,batch):
        sl=slice(start,start+batch)
        x,a,y = (np.asarray(data[k][sl],np.float32) for k in ("depth","angles","target"))
        clean=np.asarray(data["clean_depth"][sl],np.float32) if "clean_depth" in data else x
        pred=infer(session,x,a)
        cp=pred if "clean_depth" not in data else infer(session,clean,a)
        scores[sl],danger[sl],misses[sl]=frame_metrics(x,y,pred,cp)
    by={group:{tag:summarise(scores,danger,misses,ids) for tag,ids in levels.items()}
        for group,levels in masks.items()}
    return {"overall":by.pop("all")["all"],"by_group":by}


def read_data(path):
    with np.load(path,allow_pickle=False) as pack:
        data={k:pack[k] for k in ("depth","angles","target","clean_depth","variant","aug_kind","case_id","layout_seed")
              if k in pack}
    required=("depth","angles","target")
    if not all(k in data for k in required):
        raise ValueError(f"Archive is missing {required}: {path}")
    n=len(data["depth"])
    if not n or any(data[k].shape!=(n,*shape) for k,shape in
                    (("depth",(12,24)),("angles",(2,)),("target",(4,5)))):
        raise ValueError(f"Unexpected expanded split array shapes: {path}")
    if "clean_depth" in data and data["clean_depth"].shape!=data["depth"].shape:
        raise ValueError("Clean and observed frames are not aligned")
    for k in (*required,"clean_depth"):
        if k in data and not np.isfinite(data[k]).all():
            raise ValueError(f"Non-finite {k} in {path}")
    if np.any(data["target"]<0) or np.any(data["target"]>1):
        raise ValueError("Terrain supervision must be in [0,1]")
    return data


def audit(expanded, models, output, batch):
    if output.exists() or batch<1:
        raise ValueError("Use a fresh JSON output and positive batch size")
    opts=ort.SessionOptions()
    opts.inter_op_num_threads=opts.intra_op_num_threads=1
    sessions={name:ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
              for name,path in models.items()}
    report=dict(model_files={name:{"name":p.name, "sha256":sha256(p)} for name,p in models.items()},
                loss_coefficients=COEFFICIENTS, risk_thresholds={"label_ge":.55,"prediction_lt":.30},
                sectors_per_head=5, heads=list(HEADS), onnxruntime=ort.__version__,
                scope="Every frame saved in static/test.npz and rollout/test.npz; no resampling.",
                note="All zero-risk denominators have null miss_rate. Domain losses are equally weighted.",
                splits={})
    for kind in ("static","rollout"):
        path=expanded/kind/"test.npz"
        data=read_data(path)
        n=len(data["depth"])
        masks=groups(data,n)
        meta={"n_frames":n,"sha256":sha256(path),"clean_depth_present":"clean_depth" in data}
        if "layout_seed" in data:
            seeds=np.unique(data["layout_seed"])
            meta.update(n_layouts=int(len(seeds)), min_layout_seed=int(seeds.min()),max_layout_seed=int(seeds.max()))
        report["splits"][kind]=dict(data=meta,models={name:model_report(sess,data,masks,batch)
                                                  for name,sess in sessions.items()})
    report["equal_domain_loss"]={name:float(np.mean(
        [report["splits"][k]["models"][name]["overall"]["loss"] for k in ("static","rollout")]))
        for name in models}
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix(output.suffix+".tmp")
    tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(output)


def test_metric_parity():
    """Use the actual objective and validate bodies of multi_fit.py with a CPU test net."""
    import ast
    import torch
    from torch import nn
    rng=np.random.default_rng(320411)
    n=521  # Partial second validation batch.
    x=rng.uniform(0.,4.,(n,12,24)).astype(np.float32)
    x[rng.random(x.shape)<.25]=0.
    x[0]=0.
    clean=rng.uniform(.2,4.,x.shape).astype(np.float32)
    a=rng.uniform(-.2,.2,(n,2)).astype(np.float32)
    y=rng.uniform(0.,1.,(n,4,5)).astype(np.float32)
    y[0,2:]=.55
    class Probe(nn.Module):
        def forward(self, d, angle):
            p=torch.nn.functional.adaptive_avg_pool2d((d/4.).unsqueeze(1),(1,5)).reshape(-1,1,5)
            return torch.clamp(p+torch.tensor([0.,.03,-.12,-.04])[None,:,None]+angle[:,:1,None],0.,1.)
    net=Probe()
    # These are the installed trainer's two pure nested functions. No main(), file
    # writing, CUDA binding, optimizer, or training graph is executed by this test.
    source=Path(__file__).with_name("multi_fit.py")
    main=next(t for t in ast.parse(source.read_text(encoding="utf-8")).body
              if isinstance(t,ast.FunctionDef) and t.name=="main")
    funcs=[t for t in main.body if isinstance(t,ast.FunctionDef) and t.name in ("pack","objective","validate")]
    if len(funcs)!=3:
        raise AssertionError("Update parity test after trainer refactor")
    namespace={"torch":torch,"net":net}
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(source),"exec"),namespace)
    tx,ta,ty,tc=(torch.from_numpy(t) for t in (x,a,y,clean))
    ref=namespace["validate"]((tx,ta,ty,tc))
    with torch.no_grad():
        p=net(tx,ta).numpy(); cp=net(tc,ta).numpy()
    scores,den,num=frame_metrics(x,y,p,cp)
    got=summarise(scores,den,num,np.arange(n))
    assert abs(got["loss"]-ref["loss"])<2e-6 and abs(got["weighted_mae"]-ref["weighted_mae"])<2e-6
    assert got["risk"]["combined"]["missed"]==ref["missed_risk"]
    assert got["risk"]["combined"]["high_risk"]==ref["high_risk"]
    expected=torch.nn.functional.adaptive_avg_pool2d((tx>0).float().unsqueeze(1),(1,5)).reshape(-1,1,5)
    np.testing.assert_allclose(sector_visibility(x),expected.numpy(),atol=1e-7)
    mask=groups({"depth":x,"variant":np.arange(n)%3,"aug_kind":np.arange(n)%4},n)
    assert sum(map(len,mask["variant_by_augmentation"].values()))==n
    assert len(mask["observed_valid_fraction"]["zero"])==1
    assert summarise(scores,np.zeros_like(den),np.zeros_like(num),np.arange(n))["risk"]["drop"]["miss_rate"] is None
    print("Matched training-validation loss, weighted MAE, visibility pooling and integer risk counts on 521 CPU frames.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--expanded",type=Path)
    p.add_argument("--published",type=Path)
    p.add_argument("--previous",type=Path)
    p.add_argument("--candidate",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--batch",type=int,default=256)
    a=p.parse_args()
    if a.self_test:
        test_metric_parity()
        return
    if any(v is None for v in (a.expanded,a.published,a.previous,a.candidate,a.out)):
        p.error("Provide --expanded, --published, --previous, --candidate and --out")
    audit(a.expanded,dict(published=a.published,previous_candidate=a.previous,candidate=a.candidate),a.out,a.batch)


if __name__=="__main__":
    main()
