"""Tutorial part 2: train RFM with and without the OT coupling on S^2.

Two runs that differ only in the coupling:
  * RFM (independent pairing)        method="independent"
  * RO-CFM (minibatch OT, rocfm)     method="ot"
Same target, network (6 x 256 time-conditioned MLP), optimizer (AdamW,
lr 1e-3, cosine schedule, gradient clipping 1), 8000 iterations at batch 512.

Reported:
  * final training loss (mean of the last 50 steps);
  * sample quality vs number of Euler steps (NFE): geodesic W1 to held-out
    target samples, and the smallest NFE within 1.15x of the NFE-50 W1.

Usage:  python tutorial/02_train_and_sample.py [--seeds 0 1 2] [--iters 8000] [--device cuda]
"""

import argparse
import time

import numpy as np
import torch

from rocfm import couple
from sphere_common import SphereVelocity, VMFMixture, rfm_loss, sample, uniform_sphere, w1_sphere

NFE_GRID = [1, 2, 3, 4, 6, 8, 12, 20, 50]
PAPER = {
    "independent": {"loss": 0.767, "nfe": 8,
                    "w1": [0.708, 0.306, 0.131, 0.116, 0.088, 0.088, 0.072, 0.073, 0.071]},
    "ot": {"loss": 0.006, "nfe": 2,
           "w1": [0.111, 0.078, 0.077, 0.087, 0.073, 0.081, 0.069, 0.073, 0.071]},
}


def train(method, seed, args, device):
    torch.manual_seed(seed)
    target = VMFMixture()
    net = SphereVelocity(args.d_model, args.num_layers).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters)
    losses, skipped = [], 0
    t0 = time.time()
    for it in range(args.iters):
        x1 = target.sample(args.batch).to(device)
        x0 = uniform_sphere(args.batch, device=device)
        x0, x1, _ = couple(x0, x1, "sphere", method=method)    # <- rocfm
        loss = rfm_loss(net, x0, x1)
        if not torch.isfinite(loss):
            # an exactly antipodal pair has no unique geodesic (measure zero)
            skipped += 1
            print(f"[{method}] it {it + 1}: non-finite loss, step skipped ({skipped} total)")
            sched.step()
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if (it + 1) % max(1, args.iters // 10) == 0:
            print(f"[{method}] it {it + 1:5d}/{args.iters}  loss {np.mean(losses[-50:]):.4f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    return net.eval(), float(np.mean(losses[-50:])), time.time() - t0


def evaluate(net, seed, args, device):
    gen = torch.Generator().manual_seed(1000 + seed)
    ref = VMFMixture().sample(args.n_ref, generator=gen).to(device)
    w1 = {}
    for nfe in NFE_GRID:
        w1[nfe] = float(np.mean([w1_sphere(sample(net, args.n_ref, nfe, device, generator=gen), ref)
                                 for _ in range(3)]))
    conv = w1[max(NFE_GRID)]
    nfe_q = next(k for k in NFE_GRID if w1[k] <= 1.15 * conv)
    return w1, nfe_q


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=8000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=6)
    p.add_argument("--n_ref", type=int, default=4000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0],
                   help="training seeds (NFE->qual. is reported as the median over seeds)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=8, help="CPU threads used by torch")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    runs = {m: [] for m in ("independent", "ot")}
    for seed in args.seeds:
        for method in runs:
            net, final_loss, secs = train(method, seed, args, device)
            w1, nfe_q = evaluate(net, seed, args, device)
            runs[method].append({"loss": final_loss, "w1": w1, "nfe": nfe_q, "secs": secs})

    print(f"\n== results ({args.iters} iterations, batch {args.batch}, seeds {args.seeds}, {device}) ==")
    print(f"{'coupling':12s} {'final loss':>16s} {'paper':>6s} {'NFE->qual. (per seed)':>24s} {'paper':>6s} {'train s':>8s}")
    for method, rs in runs.items():
        losses = np.array([r["loss"] for r in rs])
        nfes = [r["nfe"] for r in rs]
        loss_s = f"{losses.mean():.4f}" + (f"+-{losses.std():.4f}" if len(rs) > 1 else "")
        nfe_s = f"{int(np.median(nfes))} ({'/'.join(map(str, nfes))})"
        ref = PAPER[method]
        print(f"{method:12s} {loss_s:>16s} {ref['loss']:6.3f} {nfe_s:>24s} {ref['nfe']:6d} "
              f"{np.mean([r['secs'] for r in rs]):8.0f}")
    print("NFE->qual.: smallest NFE whose W1 is within 1.15x of the NFE-50 W1 (median over seeds)")
    print("\ngeodesic W1 to held-out samples vs NFE (mean over seeds):")
    print("NFE              " + "".join(f"{k:>7d}" for k in NFE_GRID))
    for method, rs in runs.items():
        mean = [np.mean([r["w1"][k] for r in rs]) for k in NFE_GRID]
        print(f"{method:12s}     " + "".join(f"{w:7.3f}" for w in mean))
        print(f"{'  paper':12s}     " + "".join(f"{w:7.3f}" for w in PAPER[method]["w1"]))

if __name__ == "__main__":
    main()
