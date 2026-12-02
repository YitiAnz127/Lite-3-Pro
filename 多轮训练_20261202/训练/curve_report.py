"""Plot measured stage loss and realized closed-loop returns from the training records."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def records(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    fig,(left,right)=plt.subplots(1,2,figsize=(11.5,4.0),constrained_layout=True)
    previous=0
    for stage in (1,2,3):
        rows=records(a.root/f"round{stage}/epochs.jsonl")
        x=np.array([v["epoch"] for v in rows])+previous
        left.plot(x,[v["val_loss"] for v in rows],color="#096a68",label="Validation" if stage==1 else None,lw=2.2)
        left.plot(x[1:],[v["training_loss"] for v in rows[1:]],color="#a85e37",label="Training" if stage==1 else None,lw=1.65)
        if stage>1:left.axvline(previous,color=".65",lw=1,ls=":")
        left.text(previous+(x[-1]-previous)*.4,.97,f"Stage {stage}",transform=left.get_xaxis_transform(),fontsize=9,va="top")
        previous=x[-1]
    left.set(xlabel="Cumulative training epochs",ylabel="Composite loss",title="Perception training")
    rows=records(a.root/"reward_opt/generations.jsonl")
    x=[r["generation"] for r in rows]
    monitor=[r["selected_monitor"]["mean_reward"] for r in rows]
    explore=[r["current_draw_mean_reward"] for r in rows]
    right.plot(x,monitor,color="#096a68",lw=2.2,marker="o",label="Selected policy, fixed monitor")
    right.plot(x,explore,color="#995b36",lw=1.55,marker=".",ls="--",label="Exploratory policies, search cases")
    final_curve = a.root/"final_return_check.json"
    if final_curve.exists():
        checked=json.loads(final_curve.read_text(encoding="utf-8"))["curve"]
        vals=[r["mean_reward"] for r in checked if r["generation"] != "repeat"]
        right.plot(x, vals, color="#455a8d", linestyle=":", marker="s", markersize=3.8,
                   label="Final controller, replayed on monitor")
    right.set(xlabel="Reward-search generation",ylabel="Mean episode return",title="Physically simulated episode returns",xticks=x)
    for ax in (left,right):
        ax.grid(alpha=.19);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
        ax.legend(loc="best",fontsize=8,frameon=False)
    fig.savefig(a.out,dpi=190)
    plt.close(fig)

if __name__=="__main__":main()

