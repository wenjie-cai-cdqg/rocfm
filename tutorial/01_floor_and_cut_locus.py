"""Tutorial part 1: the conditional-variance floor of a coupling (no training).

For a coupling pi of base and data samples, the flow-matching loss of any
network is at least the floor
    V(pi) = E_t E_x Var(u_t | x_t = x).

This script compares independent pairing with the minibatch OT coupling on S^2:
  * the floor V (kNN estimate) and transport cost C at B = 256;
  * the near-cut mass: fraction of pairs with pi - d(x0, x1) < 0.1 pi;
  * the floor ratio V_ind / V_ot as a function of the batch size B.

Usage:  python tutorial/01_floor_and_cut_locus.py [--batches 16 64 256 512 1024 4096]
"""

import argparse
import math
import time

import torch

from rocfm import couple
from sphere_common import VMFMixture, geodesic_path, knn_floor, uniform_sphere

PAPER = {"V_ind": 2.075, "V_ot": 0.026, "V_ratio": 80.1, "C_ratio": 8.5,
         "near_cut_ind": 0.0249, "near_cut_ot": 0.0,
         "bsweep": {16: 6.9, 64: 23.3, 256: 81.6, 512: 132.5, 1024: 205.1, 4096: 430.7}}


def coupled_pairs(target, B, n_pairs, method, gen):
    """n_pairs (x0, x1) pairs, coupled independently within each batch of B."""
    x0s, x1s = [], []
    for _ in range(max(1, n_pairs // B)):
        x1 = target.sample(B, generator=gen)
        x0 = uniform_sphere(B, generator=gen)
        x0, x1, _ = couple(x0, x1, "sphere", method=method)
        x0s.append(x0)
        x1s.append(x1)
    return torch.cat(x0s), torch.cat(x1s)


def floor_and_cost(x0, x1, gen, ts=(0.25, 0.5, 0.75)):
    sq = torch.acos((x0 * x1).sum(-1).clamp(-1.0, 1.0)) ** 2
    V = sum(knn_floor(*geodesic_path(x0, x1, torch.full((x0.shape[0], 1), t)), generator=gen)
            for t in ts) / len(ts)
    near_cut = float((math.pi - sq.sqrt() < 0.1 * math.pi).float().mean())
    return V, float(sq.mean()), near_cut


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_pairs", type=int, default=25600)
    p.add_argument("--batches", type=int, nargs="+", default=[16, 64, 256, 512, 1024])
    p.add_argument("--threads", type=int, default=8, help="CPU threads used by torch")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    gen = torch.Generator().manual_seed(args.seed)
    target = VMFMixture()
    t0 = time.time()

    print("== floor, cost and near-cut mass at B = 256 ==")
    res = {}
    for method in ("independent", "ot"):
        x0, x1 = coupled_pairs(target, 256, args.n_pairs, method, gen)
        res[method] = floor_and_cost(x0, x1, gen)
        V, C, nc = res[method]
        print(f"{method:12s} V = {V:.3f}   C = E[d^2] = {C:.3f}   near-cut mass = {100 * nc:.2f}%")
    (Vi, Ci, nci), (Vo, Co, nco) = res["independent"], res["ot"]
    print(f"floor ratio V_ind / V_ot = {Vi / Vo:.1f}x   (paper {PAPER['V_ratio']}x; "
          f"V {PAPER['V_ind']} -> {PAPER['V_ot']})")
    print(f"cost ratio  C_ind / C_ot = {Ci / Co:.1f}x   (paper {PAPER['C_ratio']}x)")
    print(f"near-cut mass {100 * nci:.2f}% -> {100 * nco:.2f}%   "
          f"(paper {100 * PAPER['near_cut_ind']:.2f}% -> {100 * PAPER['near_cut_ot']:.2f}%)")

    print("\n== OT floor vs batch size (the independent floor does not depend on B) ==")
    print(f"{'B':>6s} {'V_ind/V_ot':>11s} {'paper':>7s}")
    for B in args.batches:
        n = (args.n_pairs // B) * B
        Vi_B = floor_and_cost(*coupled_pairs(target, B, n, "independent", gen), gen)[0]
        Vo_B = floor_and_cost(*coupled_pairs(target, B, n, "ot", gen), gen)[0]
        ref = PAPER["bsweep"].get(B)
        print(f"{B:6d} {Vi_B / Vo_B:10.1f}x {'' if ref is None else f'{ref:6.1f}x'}")
    print(f"\ndone in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
