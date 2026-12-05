# RO-CFM

Code for *Straight Flows on Curved Spaces: Optimal Couplings and Spectral Chords for Riemannian Flow Matching* (AAAI-27).

RO-CFM changes how training pairs and their velocity targets are constructed in Riemannian flow matching. Minibatch optimal transport pairs base and data samples using squared manifold distance. On triangle meshes, spectral chords interpolate endpoints in Laplace–Beltrami coordinates and project each intermediate point back to the surface. The resulting position and tangent velocity can be used in an existing flow-matching loss.

## Installation

Use Python 3.10 or later. The core package depends on PyTorch, NumPy and SciPy. Run the examples from the repository root.

```bash
git clone https://github.com/wenjie-cai-cdqg/rocfm.git
cd rocfm
python -m pip install -e .
```

To compute mesh eigenpairs with libigl and run the full test suite, install the optional dependencies.

```bash
python -m pip install -e ".[mesh,test]"
python -m pytest -q
```

## Pair a minibatch on the sphere

This example draws uniform base points and a target batch concentrated around the north pole. The assignment preserves every target in the batch and minimizes the sum of squared great-circle distances.

```python
import torch
from torch.nn.functional import normalize
from rocfm import cost_matrix, couple

rng = torch.Generator().manual_seed(0)
x0 = normalize(torch.randn(32, 3, generator=rng), dim=-1)
x1 = normalize(torch.randn(32, 3, generator=rng) + torch.tensor([0., 0., 2.]), dim=-1)

_, paired_x1, perm = couple(x0, x1, cost="sphere", method="ot")
cost = cost_matrix(x0, x1, "sphere")
print("Random pairing:", cost.diag().mean().item())
print("Optimal pairing:", cost[torch.arange(len(x0)), perm].mean().item())
```

Use `(x0, paired_x1)` in the training loss. The package also provides flat-torus, Poincaré-ball, affine-invariant SPD and Euclidean costs. Use `method="independent"` for the baseline or `method="sinkhorn"` for entropically regularized matching.

## Run the sphere experiments

Both tutorials generate their own data, a uniform base and a four-component von Mises–Fisher target on the sphere.

| Command | What it measures |
| --- | --- |
| `python tutorial/01_floor_and_cut_locus.py --batches 256` | Conditional velocity variance, transport cost and frequency of near-antipodal pairs at batch size 256. No training is required. |
| `python tutorial/02_train_and_sample.py --seeds 0 1 2` | Training loss and geodesic Wasserstein distance across sampling step counts, with independent and optimal pairing. |

The training script defaults to 8,000 updates per method and seed. For a short CPU run, use `--device cpu --iters 20 --batch 32 --d_model 32 --num_layers 2 --n_ref 128 --seeds 0`. Columns labeled `paper` show reference values from the manuscript alongside the measurements from the current run. The tutorial sampler uses projected Euler updates. The paper’s one-step exactness result assumes an exponential-map update and the exact velocity field.

## Spectral chords on a mesh

Given vertices `v`, triangle indices `f`, and two batches of points on the same connected mesh, the following constructs training positions and velocities.

```python
import torch
from rocfm import SpectralChord, SpectralEmbedding, couple, spectral_basis

eigvals, eigfns = spectral_basis(v, f, k=40)
emb = SpectralEmbedding(v, f, eigvals, eigfns, metric="commutetime")
x0, x1, _ = couple(x0, x1, cost=emb, method="ot")
t = torch.rand_like(x0[:, :1])
x_t, u_t = SpectralChord(emb).cond_path(x0, x1, t)
```

For disconnected meshes, supply vertex component labels to the basis and embedding, and use `couple_stratified` to match within components. The base and target distributions must assign the same mass to each component. The mesh tests include a torus and a two-component example with stored eigenpairs. [Mesh tests](tests/test_chords.py) · [Reference fixtures](tests/fixtures/README.md)

## Numerical notes

- The released triangle projection can select a suboptimal boundary point near an obtuse vertex. Long spectral chords can also jump between surface regions during decoding.
- The single-component eigensolver uses a zero shift, which can make factorization fail on some regular grids. `SpectralEmbedding` also accepts precomputed eigenpairs.
- Float32 Poincaré distances lose precision near the unit-ball boundary. The log-domain Sinkhorn routine expects a positive mean batch cost.
- The sphere diagnostic reports variance summed over coordinates. The training loss divides the squared velocity error by three. Use the same normalization when comparing absolute values.

The repository contains the core implementation, sphere tutorials and regression fixtures. Adapters for the original RFM codebase are in [the integration module](rocfm/integrations/manifm.py). [Upstream Riemannian Flow Matching](https://github.com/facebookresearch/riemannian-fm)

## License

The software is distributed under the [MIT License](LICENSE).
