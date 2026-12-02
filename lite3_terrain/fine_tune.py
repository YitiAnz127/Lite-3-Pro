"""Fine-tune the existing perception checkpoint on aggregated physical-rollout states."""

import argparse
import json
from pathlib import Path

import numpy as np

from .train import bind_gpu


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical-gpu", required=True, type=int)
    p.add_argument("--min-free-mib", default=2400, type=int)
    p.add_argument("--static", required=True, type=Path)
    p.add_argument("--rollouts", required=True, type=Path)
    p.add_argument("--init", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--seed", type=int, default=617)
    args = p.parse_args()
    if args.out.exists() or args.epochs < 1:
        p.error("Use a fresh output directory and a positive epoch count.")
    gpu = bind_gpu(args.physical_gpu, args.min_free_mib)
    import torch
    from .network import TerrainNet, export_verified

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Physical GPU binding failed.")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    def load(root, split, paired=False):
        keys = ["depth", "angles", "target"] + (["clean_depth"] if paired else [])
        with np.load(root / (split + ".npz")) as pack:
            return tuple(
                torch.tensor(pack[key], dtype=torch.float32, device="cuda") for key in keys
            )

    def weights(y):
        return torch.cat((1 + 2.5 * (1 - y[:, :1]), 1 + 3 * y[:, 1:]), dim=1)

    @torch.no_grad()
    def metrics(data):
        model.eval()
        x, a, y = data[:3]
        pred = torch.cat([model(i, j) for i, j in zip(x.split(384), a.split(384))])
        err = (pred - y).abs()
        labels = y[:, 2:] >= 0.55
        missed = (pred[:, 2:] < 0.30) & labels
        return dict(
            weighted_mae=float((weights(y) * err).mean()),
            mae_heads=err.mean((0, 2)).tolist(),
            high_risk_sectors=int(labels.sum()),
            missed_risk_sectors=int(missed.sum()),
            n=len(x),
        )

    static = load(args.static, "train")
    rollout = load(args.rollouts, "train", True)
    validation = {"static": load(args.static, "val"), "rollout": load(args.rollouts, "val", True)}
    model = TerrainNet().cuda()
    model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True))
    args.out.mkdir(parents=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00025, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.000035)
    config = dict(
        physical_gpu=gpu,
        seed=args.seed,
        epochs=args.epochs,
        optimizer="AdamW",
        initial_lr=0.00025,
        final_lr=0.000035,
        weight_decay=0.0001,
        grad_norm_clip=1.0,
        static_batch=144,
        rollout_batch=112,
        train_static=len(static[0]),
        train_rollout=len(rollout[0]),
        heads=["free", "lift", "drop", "person"],
        extra_underprediction=0.35,
        clean_supervision=0.20,
        pair_consistency=0.15,
        initial_checkpoint=str(args.init),
    )
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    best = float("inf")
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            order = torch.randperm(len(static[0]), device="cuda")
            loss_total = 0.0
            for iteration, sids in enumerate(order.split(144)):
                rids = torch.randint(len(rollout[0]), (112,), device="cuda")
                xs, as_, ys = (v[sids] for v in static)
                xr, ar, yr, clean = (v[rids] for v in rollout)
                x, a, y = torch.cat((xs, xr)), torch.cat((as_, ar)), torch.cat((ys, yr))
                if iteration % 2 == 0:
                    x, y, clean = x.flip((2,)), y.flip((2,)), clean.flip((2,))
                    a = a * a.new_tensor([-1.0, 1.0])
                pred = model(x, a)
                clean_pred = model(clean, a[-len(rids) :])
                reference = y[-len(rids) :]
                core = (weights(y) * (pred - y).square()).mean()
                # Underestimating a nearby drop or crossing person has a higher cost.
                safety = (y[:, 2:] * (y[:, 2:] - pred[:, 2:]).relu().square()).mean()
                clean_loss = (weights(reference) * (clean_pred - reference).square()).mean()
                # Match same-pose predictions only where the degraded sector has depth support.
                visible = torch.nn.functional.adaptive_avg_pool2d(
                    (x[-len(rids) :] > 0).float().unsqueeze(1), (1, 5)
                ).reshape(-1, 1, 5)
                pair = (visible * (pred[-len(rids) :] - clean_pred.detach()).square()).mean()
                loss = core + 0.35 * safety + 0.20 * clean_loss + 0.15 * pair
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                loss_total += float(loss.detach())
            schedule.step()
        vals = {name: metrics(data) for name, data in validation.items()}
        score = 0.5 * (vals["static"]["weighted_mae"] + vals["rollout"]["weighted_mae"])
        row = dict(epoch=epoch, score=score, validation=vals)
        if epoch:
            row["mean_batch_loss"] = loss_total / (iteration + 1)
        with (args.out / "epochs.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if score < best:
            best = score
            torch.save(model.state_dict(), args.out / "best.pt")
            (args.out / "selected.json").write_text(json.dumps(row, indent=2))
        if epoch % 4 == 0 or epoch == args.epochs:
            print(
                f"epoch {epoch}: static {vals['static']['weighted_mae']:.4f}, rollout {vals['rollout']['weighted_mae']:.4f}",
                flush=True,
            )
    model.load_state_dict(torch.load(args.out / "best.pt", weights_only=True))
    model.cpu().eval()
    x = torch.cat([v[0][:96].cpu() for v in validation.values()])
    a = torch.cat([v[1][:96].cpu() for v in validation.values()])
    diff = export_verified(model, x, a, args.out)
    print(
        f"Completed on physical GPU {gpu['physical_index']}; ONNX max difference {diff:.3g}",
        flush=True,
    )


if __name__ == "__main__":
    main()
