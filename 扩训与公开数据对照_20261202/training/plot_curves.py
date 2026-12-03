"""Render the measured losses and returns recorded by this experiment."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("."));p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    fig,(loss,ret)=plt.subplots(1,2,figsize=(11.4,4),layout="constrained")
    start=0
    for i in (1,2,3):
        data=rows(args.root/f"phase{i}"/"epochs.jsonl")
        xs=[start+r["epoch"] for r in data]
        loss.plot(xs,[r["val_loss"] for r in data],color="#146a73",label="Validation loss" if i==1 else None)
        loss.plot(xs[1:],[r["training_loss"] for r in data[1:]],color="#ba683f",label="Training objective (incl. anchor)" if i==1 else None)
        if i>1:loss.axvline(start,ls=":",color="grey")
        loss.text(start+(xs[-1]-start)*.28,.96,f"Stage {i}",transform=loss.get_xaxis_transform(),va="top",fontsize=8)
        start=xs[-1]
    g=rows(args.root/'reward'/'generations.jsonl');x=[r["generation"] for r in g]
    ret.plot(x,[r["selected_monitor"]["mean_reward"] for r in g],"o-",c="#146a73",label="Selected, fixed monitor (12 cases)")
    ret.plot(x,[r["current_draw_mean_reward"] for r in g],".--",c="#ba683f",label="Exploration, search cases")
    ret.set(title="CEM episode returns",xlabel="Search generation",ylabel="Mean return",xticks=x)
    loss.set(title="Surface-residual perception",xlabel="Cumulative epochs",ylabel="Loss")
    for ax in (loss,ret):
        ax.grid(alpha=.18);ax.legend(fontsize=8,frameon=False);ax.spines[["top","right"]].set_visible(False)
    fig.savefig(args.out,dpi=180);plt.close(fig)
if __name__=="__main__":main()

