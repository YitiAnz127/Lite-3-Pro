"""Train the depth-to-local-terrain model; select the checkpoint on held-out layout seeds."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import numpy as np


def bind_gpu(index, minimum):
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    print("Physical index, UUID, model, free MiB, utilization %\n" + raw, flush=True)
    for row in csv.reader(raw.splitlines(), skipinitialspace=True):
        if int(row[0]) == index:
            if int(row[3]) < minimum:
                raise RuntimeError(f"GPU {index} now has only {row[3]} MiB free")
            os.environ["CUDA_VISIBLE_DEVICES"] = row[1]
            return dict(
                physical_index=index,
                uuid=row[1],
                name=row[2],
                free_mib=int(row[3]),
                utilization=int(row[4]),
            )
    raise RuntimeError("GPU index missing")


def train(args):
    gpu = bind_gpu(args.physical_gpu, args.min_free_mib)
    import torch
    from .network import TerrainNet, export_verified

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Failed to bind the requested physical GPU")
    print("Training Lite3 terrain perception on physical GPU", gpu["physical_index"], flush=True)

    def load(name):
        with np.load(args.data / f"{name}.npz") as f:
            return tuple(
                torch.as_tensor(f[k].astype(np.float32), device="cuda")
                for k in ("depth", "angles", "target")
            )

    train_x, train_a, train_y = load("train")
    val_x, val_a, val_y = load("val")
    net = TerrainNet().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00012)
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(
        gpu=gpu,
        pid=os.getpid(),
        seed=args.seed,
        train_frames=len(train_x),
        val_frames=len(val_x),
        epochs=args.epochs,
        batch=args.batch,
        heads=["free", "lift", "drop", "person"],
    )
    (args.out / "training.json").write_text(json.dumps(config, indent=2))
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        net.train()
        order = torch.randperm(len(train_x), device="cuda")
        running = torch.zeros((), device="cuda")
        for i, ids in enumerate(order.split(args.batch)):
            x, a, y = train_x[ids], train_a[ids], train_y[ids]
            if i % 2 == 0:
                x = x.flip((2,))
                a = a * torch.tensor([-1.0, 1.0], device="cuda")
                y = y.flip((2,))
            pred = net(x, a)
            importance = torch.cat((1 + 2.5 * (1 - y[:, :1]), 1 + 3.0 * y[:, 1:]), dim=1)
            loss = ((pred - y).square() * importance).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.detach() * len(ids)
        scheduler.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(x, a) for x, a in zip(val_x.split(512), val_a.split(512))])
            error = (pred - val_y).abs()
            importance = torch.cat((1 + 2.5 * (1 - val_y[:, :1]), 1 + 3 * val_y[:, 1:]), dim=1)
            score = float((importance * error).mean().item())
        row = dict(
            epoch=epoch,
            train_mse=float(running / len(train_x)),
            val_weighted_mae=score,
            val_mae_by_head=error.mean((0, 2)).tolist(),
        )
        with (args.out / "epochs.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if epoch == 1 or epoch % 5 == 0:
            print(row, flush=True)
        if score < best:
            best = score
            torch.save(net.state_dict(), args.out / "best.pt")
            (args.out / "selection.json").write_text(json.dumps(row, indent=2))
    net.load_state_dict(torch.load(args.out / "best.pt", weights_only=True))
    net.cpu().eval()
    discrepancy = export_verified(net, val_x[:192].cpu(), val_a[:192].cpu(), args.out)
    print(
        f"Completed training on GPU {args.physical_gpu}; ONNX maximum difference {discrepancy:.3g}",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical-gpu", type=int, required=True)
    p.add_argument("--min-free-mib", type=int, default=2100)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=193)
    args = p.parse_args()
    if args.out.exists():
        p.error("Output already exists")
    train(args)
