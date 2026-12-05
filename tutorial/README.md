# Tutorial: optimal couplings on the sphere

Riemannian flow matching on S² with and without the minibatch OT coupling of
rocfm.

- Target: four von Mises–Fisher components (κ = 30) at ±e_z and ±e_x.
- Base: uniform on S².

| script | measures |
|---|---|
| `01_floor_and_cut_locus.py` | conditional-variance floor V, transport cost, near-cut mass, floor ratio vs batch size (no training) |
| `02_train_and_sample.py` | final training loss, geodesic W1 vs number of Euler steps |

`sphere_common.py` holds the S² setup: target, geodesic paths, velocity
network, sampler, metrics.

## Run

From the repository root:

```bash
pip install -e .
python tutorial/01_floor_and_cut_locus.py
python tutorial/02_train_and_sample.py --seeds 0 1 2
```

The coupling is the only change to the training step:

```python
x1 = target.sample(batch)
x0 = uniform_sphere(batch)
x0, x1, _ = couple(x0, x1, "sphere", method="ot")   # method="independent": plain RFM
loss = rfm_loss(net, x0, x1)
```
