"""Scaffolding for the S^2 tutorial: target distribution, sphere geometry,
velocity network, sampler and metrics.
"""

import math

import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from rocfm import cost_matrix


def _frame(mu):
    """Orthonormal frame whose last column is mu."""
    a = torch.tensor([1.0, 0.0, 0.0]) if abs(float(mu[0])) < 0.9 else torch.tensor([0.0, 1.0, 0.0])
    t1 = a - (a @ mu) * mu
    t1 = t1 / t1.norm()
    return torch.stack([t1, torch.linalg.cross(mu, t1), mu], dim=1)


class VMFMixture:
    """Equal-weight mixture of vMF(mu_i, kappa) on S^2.  Default: modes at the
    north and south poles (an antipodal pair) and at +-e_x, concentration 30."""

    def __init__(self, mus=None, kappa=30.0):
        if mus is None:
            mus = [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]
        self.mus = [torch.tensor(m) / torch.tensor(m).norm() for m in mus]
        self.kappa = kappa
        self.frames = [_frame(m) for m in self.mus]

    def sample(self, n, generator=None):
        k = len(self.mus)
        counts = torch.bincount(torch.randint(k, (n,), generator=generator), minlength=k)
        out = []
        for frame, c in zip(self.frames, counts.tolist()):
            u = torch.rand(c, generator=generator)
            # inverse-CDF of the vMF cosine on S^2
            w = (1.0 + torch.log(u + (1 - u) * math.exp(-2 * self.kappa)) / self.kappa).clamp(-1.0, 1.0)
            phi = 2 * math.pi * torch.rand(c, generator=generator)
            s = torch.sqrt((1 - w * w).clamp(min=0.0))
            out.append(torch.stack([s * torch.cos(phi), s * torch.sin(phi), w], dim=1) @ frame.T)
        x = torch.cat(out)
        return x[torch.randperm(n, generator=generator)]


def uniform_sphere(n, generator=None, device="cpu"):
    """Base distribution: uniform on S^2."""
    x = torch.randn(n, 3, generator=generator).to(device)
    return x / x.norm(dim=-1, keepdim=True)


def geodesic_path(x0, x1, t):
    """Constant-speed great-circle path from x0 to x1 at times t (N, 1):
    x_t = exp_{x0}(t log_{x0} x1) and its velocity u_t (closed form)."""
    cos = (x0 * x1).sum(-1, keepdim=True).clamp(-1.0, 1.0)
    theta = torch.acos(cos)
    w = x1 - cos * x0
    wn = w.norm(dim=-1, keepdim=True)
    e = torch.where(wn > 1e-7, w / wn.clamp(min=1e-7), torch.zeros_like(w))
    x_t = torch.cos(t * theta) * x0 + torch.sin(t * theta) * e
    u_t = theta * (-torch.sin(t * theta) * x0 + torch.cos(t * theta) * e)
    return x_t, u_t


def rfm_loss(net, x0, x1):
    """Riemannian CFM loss on S^2 (metric = ambient inner product), divided by
    the ambient dimension."""
    t = torch.rand(x0.shape[0], 1, device=x0.device)
    x_t, u_t = geodesic_path(x0, x1, t)
    diff = net(t, x_t) - u_t
    return (diff * diff).sum(-1).mean() / x0.shape[-1]


class TimeLinear(nn.Module):
    """Linear layer plus a time-dependent bias (initialized at zero)."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        self.t_bias = nn.Linear(1, d_out, bias=False)
        nn.init.zeros_(self.t_bias.weight)

    def forward(self, t, x):
        return self.lin(x) + self.t_bias(t)


class TimeSwish(nn.Module):
    """x * sigmoid(beta(t) * x) with a learned, positive, time-dependent beta."""

    def __init__(self, d):
        super().__init__()
        h = min(64, 4 * d)
        self.beta = nn.Sequential(nn.Linear(1, h), nn.Softplus(), nn.Linear(h, d), nn.Softplus())

    def forward(self, t, x):
        return x * torch.sigmoid(x * self.beta(t))


class SphereVelocity(nn.Module):
    """v(t, x) on S^2: MLP of width d_model with num_layers time-conditioned
    linear layers; the input is normalized to the sphere and the output projected
    to its tangent plane."""

    def __init__(self, d_model=256, num_layers=6):
        super().__init__()
        dims = [3] + [d_model] * (num_layers - 1) + [3]
        self.layers = nn.ModuleList(TimeLinear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.acts = nn.ModuleList(TimeSwish(d_model) for _ in range(num_layers - 1))

    def forward(self, t, x):
        t = t.reshape(-1, 1).expand(x.shape[0], 1)
        x = x / x.norm(dim=-1, keepdim=True)
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(t, h)
            if i < len(self.acts):
                h = self.acts[i](t, h)
        return h - (h * x).sum(-1, keepdim=True) * x


@torch.no_grad()
def sample(net, n, nfe, device, generator=None):
    """Projected Euler with nfe uniform steps from the uniform base:
    x <- normalize(x + h v(t, x))."""
    x = uniform_sphere(n, generator=generator, device=device)
    ts = torch.linspace(0, 1, nfe + 1, device=device)
    for t0, t1 in zip(ts[:-1], ts[1:]):
        x = x + (t1 - t0) * net(t0, x)
        x = x / x.norm(dim=-1, keepdim=True)
    return x


@torch.no_grad()
def w1_sphere(X, Y, max_n=1500):
    """Empirical geodesic W1 by exact matching of max_n points of each sample."""
    n = min(X.shape[0], Y.shape[0], max_n)
    D = cost_matrix(X[:n], Y[:n], "sphere").clamp(min=0).sqrt()
    row, col = linear_sum_assignment(D.cpu().numpy())
    return float(D[row, col].mean())


@torch.no_grad()
def knn_floor(x_t, u_t, k=50, n_query=4000, generator=None):
    """kNN estimate of E_x Var(u_t | x_t = x): the trace-variance of the target
    velocity over the k nearest neighbours of n_query random query points.
    Biased upward by the neighbourhood size (so an exactly zero floor reads as
    a small positive number)."""
    idx = torch.randperm(x_t.shape[0], generator=generator)[:n_query]
    knn = torch.cdist(x_t[idx], x_t).topk(k, largest=False).indices
    nb = u_t[knn]
    return float(((nb - nb.mean(dim=1, keepdim=True)) ** 2).sum(-1).mean())
