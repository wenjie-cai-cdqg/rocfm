"""rocfm: Riemannian minibatch optimal-transport couplings and spectral chords
for Riemannian flow matching.

Core API:
    couple(x0, x1, cost, method="ot")          minibatch OT coupling
    couple_stratified(x1, cost, sample_base, component_of)
                                                coupling for multi-component supports
    SpectralEmbedding(v, f, eigvals, eigfns)    spectral premetric of a mesh (also an OT cost)
    SpectralChord(embedding).cond_path(x0, x1, t)
                                                simulation-free conditional paths on meshes
    spectral_basis(v, f, k)                     Laplace-Beltrami eigenpairs (needs libigl)
"""

from .chords import SpectralChord
from .costs import COSTS, cost_matrix, spd_devectorize
from .coupling import couple, couple_stratified, sinkhorn_plan
from .spectral import SpectralEmbedding, spectral_basis

__version__ = "0.1.0.dev0"

__all__ = [
    "couple",
    "couple_stratified",
    "sinkhorn_plan",
    "cost_matrix",
    "COSTS",
    "spd_devectorize",
    "SpectralEmbedding",
    "SpectralChord",
    "spectral_basis",
    "__version__",
]
