"""Three-stage curriculum on expanded depth data with a common, layout-held-out validation objective."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .train import bind_gpu


STAGES = {
    1: (2.8e-4, 7e-5, 28, .34),
    2: (1.4e-4, 2.5e-5, 30, .44),
    3: (5.0e-5, 4e-6, 36, .50),
    4: (1.5e-5, 2e-6, 28, .50),
}


def convergence(rows):
    train = [r["training_loss"] for r in rows if "training_loss" in r]
    val = [r["val_loss"] for r in rows if "training_loss" in r]
    if len(train) < 18:
        return {"validation_plateau":False,"training_plateau":False,"enough_epochs":False}
    a,b = float(np.mean(val[-10:-5])),float(np.mean(val[-5:]))
    u,v = float(np.mean(train[-10:-5])),float(np.mean(train[-5:]))
    old=min(val[:-8]); gain=max(0.,old-min(val[-8:]))
    return dict(enough_epochs=True, val_window_means=[a,b],train_window_means=[u,v],
                recent_best_gain=gain,validation_plateau=abs(a-b)<=max(.0005,.02*max(a,b)) and gain<=max(.0005,.01*old),
                training_plateau=abs(u-v)<=.03*max(u,v))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical-gpu",type=int,required=True)
    p.add_argument("--expanded",type=Path,required=True)
    p.add_argument("--old-static",type=Path,required=True)
    p.add_argument("--old-rollout",type=Path,required=True)
    p.add_argument("--init",type=Path,required=True)
    p.add_argument("--stage",type=int,choices=STAGES,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():p.error("Use a new experiment directory")
    gpu=bind_gpu(args.physical_gpu,3200)
    import torch
    from .network import TerrainNet,export_verified
    torch.set_num_threads(1)
    seed=12020+args.stage
    torch.manual_seed(seed)
    if torch.cuda.device_count()!=1:raise RuntimeError("Could not isolate the announced GPU")
    net=TerrainNet().cuda()
    net.load_state_dict(torch.load(args.init,map_location="cpu",weights_only=True))

    def load(root,split):
        with np.load(root/(split+".npz")) as f:
            arrays=[torch.tensor(f[key],device="cuda",dtype=torch.float32) for key in ("depth","angles","target")]
            clean=torch.tensor(f["clean_depth"],device="cuda",dtype=torch.float32) if "clean_depth" in f else arrays[0]
            return (*arrays,clean)

    def pack(inputs,indices):
        return tuple(x[indices] for x in inputs)

    def objective(x,a,y,c):
        pred=net(x,a)
        cp=net(c,a)
        importance=torch.cat((1+2.5*(1-y[:,:1]),1+3*y[:,1:]),dim=1)
        core=(importance*(pred-y).square()).mean()
        safety=(y[:,2:]*(y[:,2:]-pred[:,2:]).relu().square()).mean()
        reference=(importance*(cp-y).square()).mean()
        visible=torch.nn.functional.adaptive_avg_pool2d((x>0).float().unsqueeze(1),(1,5)).reshape(-1,1,5)
        consistency=(visible*(pred-cp.detach()).square()).mean()
        return core+.35*safety+.20*reference+.15*consistency,pred

    @torch.no_grad()
    def validate(data):
        net.eval()
        total=mae=0.
        misses=risk=0
        n=len(data[0])
        for off in range(0,n,512):
            x,a,y,c=pack(data,slice(off,off+512))
            loss,pred=objective(x,a,y,c)
            importance=torch.cat((1+2.5*(1-y[:,:1]),1+3*y[:,1:]),dim=1)
            total+=float(loss)*len(x);mae+=float((importance*(pred-y).abs()).mean())*len(x)
            danger=y[:,2:]>=.55
            misses+=int((danger&(pred[:,2:]<.30)).sum());risk+=int(danger.sum())
        return dict(loss=total/n,weighted_mae=mae/n,missed_risk=misses,high_risk=risk,n=n)

    expanded=[load(args.expanded/k,"train") for k in ("static","rollout")]
    legacy=[load(k,"train") for k in (args.old_static,args.old_rollout)]
    val={k:load(args.expanded/k,"val") for k in ("static","rollout")}
    lr,min_lr,epochs,ratio=STAGES[args.stage]
    batch=640
    nr=round(batch*ratio); ns=batch-nr-80
    n_old=(56,24)
    # Cover all new static poses; sweep independent shuffled rollout orders before cycling.
    updates=math.ceil(len(expanded[0][0])/ns)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=min_lr)
    args.out.mkdir(parents=True)
    config=dict(stage=args.stage,seed=seed,gpu=gpu,lr=lr,min_lr=min_lr,max_epochs=epochs,
                batch=[ns,nr,*n_old],counts=[len(d[0]) for d in expanded+legacy],updates_per_epoch=updates,
                init=str(args.init),optimizer="AdamW",grad_clip=1.,weight_decay=.0001)
    (args.out/"config.json").write_text(json.dumps(config,indent=2))
    print(f"Stage {args.stage} training on physical GPU {gpu['physical_index']} | {config['counts']} frames",flush=True)
    rows=[];best=float("inf")
    for epoch in range(epochs+1):
        train_loss=0.
        if epoch:
            net.train()
            perms=[]
            for d,k in zip(expanded+legacy,(ns,nr,*n_old)):
                count=len(d[0])
                perms.append(torch.cat([torch.randperm(count,device="cuda") for _ in range(math.ceil(updates*k/count))])[:updates*k].reshape(updates,k))
            running=torch.zeros((),device="cuda")
            for i in range(updates):
                groups=[pack(d,ids[i]) for d,ids in zip(expanded+legacy,perms)]
                x,a,y,c=[torch.cat(items) for items in zip(*groups)]
                if i%2==0:
                    x,c,y=x.flip((2,)),c.flip((2,)),y.flip((2,))
                    a=a*a.new_tensor([-1.,1.])
                loss,_=objective(x,a,y,c)
                if i%64==0 and not bool(torch.isfinite(loss)):raise FloatingPointError("Non-finite loss")
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
                running+=loss.detach()
            train_loss=float(running/updates);schedule.step()
        metrics={name:validate(data) for name,data in val.items()}
        score=sum(v["loss"] for v in metrics.values())/len(val)
        row=dict(epoch=epoch,val_loss=score,validation=metrics)
        if epoch:row["training_loss"]=train_loss
        rows.append(row); row["plateau"]=convergence(rows)
        if score<best:
            best=score
            torch.save(net.state_dict(),args.out/"best.pt")
            (args.out/"selection.json").write_text(json.dumps(row,indent=2))
        with (args.out/"epochs.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
        if epoch%4==0 or epoch==epochs:print(epoch,train_loss,score,flush=True)
        if row["plateau"]["validation_plateau"] and row["plateau"]["training_plateau"]:break
    net.load_state_dict(torch.load(args.out/"best.pt",weights_only=True))
    net.cpu().eval()
    x,a = [torch.cat([d[i][:96].cpu() for d in val.values()]) for i in (0,1)]
    delta=export_verified(net,x,a,args.out)
    (args.out/"finished.json").write_text(json.dumps(dict(actual_epochs=epoch,onnx_max_abs=delta,plateau=rows[-1]["plateau"]),indent=2))
    print(f"Completed stage {args.stage}, epoch {epoch}, physical card {gpu['physical_index']}",flush=True)


if __name__=="__main__":
    main()

