"""Train a surface-aware residual on the deployed Lite3 perception model; monitor a fixed validation target."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .train import bind_gpu
from .multi_fit import convergence

# (initial lr, minimum lr, minimum epochs, cap, new static samples per batch)
STAGES = {1:(2.4e-4,7e-5,36,44,496), 2:(1.1e-4,2e-5,34,46,432),
          3:(3.5e-5,3e-6,32,48,392), 4:(1.0e-5,1e-6,20,34,392)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("data","replay","init","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--stage",type=int,choices=STAGES,required=True)
    ap.add_argument("--physical-gpu",type=int,required=True)
    args=ap.parse_args()
    if args.out.exists(): ap.error("Use a fresh experiment directory")
    gpu=bind_gpu(args.physical_gpu,3000)
    import torch
    from .network import export_verified
    from .surface_net import SurfaceNet

    torch.set_num_threads(1)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("GPU binding failed")
    seed=30000+args.stage
    torch.manual_seed(seed)
    net=SurfaceNet().cuda()
    state=torch.load(args.init,weights_only=True,map_location="cpu")
    if args.stage==1:
        net.base.load_state_dict(state)
    else:
        net.load_state_dict(state)

    def load(folder,split):
        with np.load(folder/(split+".npz")) as f:
            # Half precision is only for storing depth; forward and loss are float32.
            data=[torch.as_tensor(f[key],device="cuda",dtype=dtype) for key,dtype in (
                ("depth",torch.float16),("angles",torch.float32),("target",torch.float32),("clean_depth",torch.float16))]
            hard=np.ones(len(data[0]),dtype=bool)
            if "case_id" in f and "variant" in f:
                hard=np.isin(f["case_id"],[1,3,4,5,6,7]) & (f["variant"]>=1)
            return tuple(data),torch.as_tensor(np.flatnonzero(hard),device="cuda")

    def objective(x,a,y,clean):
        both,base=net.predict_pair(torch.cat((x,clean)),torch.cat((a,a)))
        pred,cp=both.chunk(2)
        teacher=base[:len(x)]
        weights=torch.cat((1+2.5*(1-y[:,:1]),1+3*y[:,1:]),dim=1)
        mse=(weights*(pred-y).square()).mean()
        safety=(y[:,2:]*(y[:,2:]-pred[:,2:]).relu().square()).mean()
        truth=(weights*(cp-y).square()).mean()
        valid=torch.nn.functional.adaptive_avg_pool2d((x>0).float().unsqueeze(1),(1,5)).reshape(-1,1,5)
        consistency=(valid*(pred-cp.detach()).square()).mean()
        val_loss=mse+.35*safety+.20*truth+.15*consistency
        # Preserve the original model where its own prediction is close to the geometric label.
        trust=(1.-(teacher-y).abs()/.12).clamp(0.,1.)
        anchor=(trust*(pred-teacher).square()).mean()
        return val_loss, anchor, pred, weights

    @torch.no_grad()
    def score(ds):
        net.eval()
        num=len(ds[0]); acc=torch.zeros(4,device="cuda")
        for off in range(0,num,256):
            x,a,y,c=(v[off:off+256].float() for v in ds)
            loss,_,pred,w=objective(x,a,y,c)
            risk=y[:,2:]>=.55
            acc+=torch.stack((loss*len(x),((pred-y).abs()*w).mean()*len(x),
                              (risk & (pred[:,2:]<.30)).sum(),risk.sum()))
        loss,mae,missed,total=acc.tolist()
        return dict(n=num,loss=loss/num,weighted_mae=mae/num,missed_risk=int(missed),high_risk=int(total))

    raw=[load(root/k,"train") for root in (args.data,args.replay) for k in ("static","rollout")]
    datasets=[d for d,_ in raw]
    latency_path=args.data/"latency"/"train.npz"
    has_delay=args.stage>1 and latency_path.exists()
    if args.stage>1 and not has_delay: raise FileNotFoundError(latency_path)
    hard_indices=raw[1][1]
    if has_delay:
        extra,_=load(args.data/"latency","train")
        extra_idx=torch.arange(len(extra[0]),device="cuda")
    else:
        extra=datasets[1];extra_idx=hard_indices
    val={k:load(args.data/k,"val")[0] for k in ("static","rollout")}
    # Half the extra quota samples a uniform *layout* before its failure-related frames.
    by_layout=[]
    if has_delay:
        with np.load(args.data/"latency"/"train_sampling_flags.npz") as flags, np.load(latency_path) as poses:
            tags=flags["feature_tags"]; seeds=poses["layout_seed"]
            keep=(tags & (2|4|8|16))!=0
            for seed_id in np.unique(seeds[keep]):
                by_layout.append(torch.as_tensor(np.flatnonzero(keep & (seeds==seed_id)),device="cuda"))
        if not by_layout: raise ValueError("No eligible prior-failure layouts")
    lr,eta,min_epochs,epochs,static_batch=STAGES[args.stage]
    sizes=[static_batch,896-static_batch-160,64,48,48]
    updates=math.ceil(len(datasets[0][0])/sizes[0])
    opt=torch.optim.AdamW(net.residual_parameters(),lr=lr,weight_decay=.0001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=eta)
    args.out.mkdir(parents=True)
    cfg=dict(physical_gpu=gpu["physical_index"],gpu_name=gpu["name"],free_mib=gpu["free_mib"],stage=args.stage,
             seed=seed,min_epochs=min_epochs,max_epochs=epochs,lr=lr,eta_min=eta,batch=sizes,
             updates_per_epoch=updates,counts=[len(d[0]) for d in datasets],priority_pool=len(extra_idx),
             balanced_priority_layouts=len(by_layout), priority_type="half delayed, half layout-balanced failure features" if has_delay else "known difficult terrain",anchor_weight=.18,
             trainable=sum(q.numel() for q in net.parameters() if q.requires_grad),frozen=sum(q.numel() for q in net.parameters() if not q.requires_grad))
    (args.out/"config.json").write_text(json.dumps(cfg,indent=2))
    print(cfg,flush=True)
    log=[];best=float("inf")
    for epoch in range(epochs+1):
        if epoch:
            net.train()
            running=torch.zeros(2,device="cuda")
            orders=[]
            for d,k in zip(datasets,sizes):
                n=len(d[0])
                ids=torch.cat([torch.randperm(n,device="cuda") for _ in range(math.ceil(k*updates/n))])
                orders.append(ids[:k*updates].reshape(updates,k))
            priority=extra_idx[torch.randint(len(extra_idx),(updates,sizes[-1]),device="cuda")]
            if by_layout:
                layout_ids=torch.randint(len(by_layout),(updates,sizes[-1]//2),device="cuda")
                balanced=torch.empty_like(layout_ids)
                for k,bag in enumerate(by_layout):
                    chosen=layout_ids==k
                    balanced[chosen]=bag[torch.randint(len(bag),(int(chosen.sum()),),device="cuda")]
                priority[:,:balanced.shape[1]]=balanced
            orders.append(priority)
            for j in range(updates):
                parts=[tuple(v[order[j]] for v in d) for d,order in zip(datasets+[extra],orders)]
                x,a,y,c=(torch.cat(v).float() for v in zip(*parts))
                if j%2==0:
                    x,c,y=x.flip((2,)),c.flip((2,)),y.flip((2,))
                    a=a*a.new_tensor([-1.,1.])
                l,anchor,_,_=objective(x,a,y,c)
                loss=l+.18*anchor
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.residual_parameters(),1.,error_if_nonfinite=True)
                opt.step()
                running+=torch.stack((loss.detach(),l.detach()))
            sch.step()
        vals={name:score(ds) for name,ds in val.items()}
        value=sum(d["loss"] for d in vals.values())/len(vals)
        row=dict(epoch=epoch,val_loss=value,validation=vals)
        if epoch:
            row["training_loss"],row["unanchored_training_loss"]=(running/updates).tolist()
        log.append(row);row["plateau"]=convergence(log)
        if value<best:
            best=value
            torch.save(net.state_dict(),args.out/"best.pt")
            (args.out/"selection.json").write_text(json.dumps(row,indent=2))
        with (args.out/"epochs.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
        if epoch%4==0:print(epoch, row.get("training_loss"),value,flush=True)
        if epoch>=min_epochs and row["plateau"]["training_plateau"] and row["plateau"]["validation_plateau"]:break
    net.load_state_dict(torch.load(args.out/"best.pt",weights_only=True))
    net.cpu().eval()
    x,a=[torch.cat([ds[i][:96].float().cpu() for ds in val.values()]) for i in (0,1)]
    diff=export_verified(net,x,a,args.out)
    (args.out/"finished.json").write_text(json.dumps(dict(actual_epochs=epoch,onnx_max_abs=diff,plateau=log[-1]["plateau"]),indent=2))
    print("Completed",args.stage,epoch,gpu["physical_index"],flush=True)

if __name__=="__main__":main()

