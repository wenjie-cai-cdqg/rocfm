# Reference fixtures

`reference.pt` holds reference inputs and outputs for the regression tests
(`tests/test_golden.py`, `tests/test_chords.py`):

- simple manifolds: sphere (B = 64, 256), flat torus (d = 2, 8), Poincaré
  ball, SPD(2), SPD(4) at B = 128. Each case stores the cost matrix, the OT
  permutation and the Sinkhorn plan (reg 0.05, 200 iterations).
- genus-1 mesh (torus of revolution, 2,048 vertices, 4,096 faces; k = 40,
  commute-time metric): mesh and eigenpairs, spectral cost, OT permutation,
  embeddings, and chord paths x_t/u_t for OT and independent pairs.
- two-component mesh (two tori; per-component basis, 18 + 6 modes): eigenpairs,
  the base draws of the stratified coupling (replayed by the test), the
  coupled batch, and component-restricted chord paths.

Plain tensors in dicts and lists; load with
`torch.load(..., weights_only=False)`.
