"""AcqSim: simulated re-acquisition of cells at another sequencing depth, gene capture and ambient RNA level (Eq. 1)."""
import numpy as np
import torch
from scipy import sparse


def reacquire(k, L, p, f, profile, max_rho, gain, generator):
    """Re-acquire a mini-batch.

    k: counts (cells x genes); L: library sizes; p: relative depth (cells x 1); f: gene capture (1 x genes);
    profile: ambient RNA profile (1 x genes); max_rho: the ambient RNA level of a cell is uniform between 0 and max_rho;
    gain: the switch u of Eq. 1 (genes with p * f > 1 gain counts). Returns the new counts and library sizes."""
    q = p * f
    k_new = torch.binomial(k, q.clamp(0, 1).expand_as(k).contiguous(), generator=generator)
    if gain:
        k_new = k_new + torch.poisson(k * (q - 1).clamp(min=0), generator=generator)
    outside = (L - k.sum(1)).clamp_min(0)                       # counts of the genes outside the panel
    L_new = (k_new.sum(1) + torch.binomial(outside, p.flatten(), generator=generator)).clamp_min(1)
    rho = torch.rand(len(k), 1, device=k.device, generator=generator) * max_rho
    ambient = torch.poisson(rho * L_new[:, None] * profile, generator=generator)
    return k_new + ambient, L_new + ambient.sum(1)


class RandRange:
    """Measurement parameters of ReAcq-Rand: a broad range that does not depend on any query."""

    def __init__(self, settings, device):
        self.depths = torch.tensor(settings.depths, dtype=torch.float32, device=device)
        self.capture_sd = settings.capture_sd
        self.max_ambient = settings.max_ambient

    def __call__(self, k, L, generator):
        i = torch.randint(len(self.depths), (len(L), 1), device=k.device, generator=generator)
        z = torch.randn(1, k.shape[1], device=k.device, generator=generator) * self.capture_sd
        f = torch.exp(z - z.median())                           # one gene capture vector per mini-batch
        profile = (k / L[:, None]).mean(0, keepdim=True)        # mean profile, scaled by the mean panel share
        return reacquire(k, L, self.depths[i], f, profile, self.max_ambient, False, generator)


class MatchedRange:
    """Measurement parameters of ReAcq-Match: sampled from the estimates of one query."""

    def __init__(self, estimate, settings):
        self.e = estimate
        self.max_rho = settings.ambient_factor * estimate.ambient

    def __call__(self, k, L, generator):
        e = self.e
        j = torch.randint(len(e.library), (len(L),), device=k.device, generator=generator)
        p = (e.library[j] / L).clamp(max=1.0)[:, None]
        f = torch.exp(e.log_capture + e.log_capture_sd * torch.randn(k.shape[1], device=k.device, generator=generator))
        return reacquire(k, L, p, f[None, :], e.profile[None, :], self.max_rho, True, generator)


def simulate(counts, depth=1.0, log_capture=None, ambient=0.0, profile=None, library=None, gain=True, seed=0):
    """Re-acquire cells with given measurement parameters.

    counts: raw counts, cells x genes (array or sparse matrix).
    depth: relative depth p between 0 and 1, one value or one value per cell.
    log_capture: log gene capture, one value per gene (default: 0, every gene is captured as before).
    ambient: ambient RNA level, the expected ambient counts as a fraction of the re-acquired library size.
    profile: share of each gene in the ambient RNA (default: all cells pooled).
    library: library sizes if `counts` holds only some of the genes (default: row sums of `counts`).
    gain: genes with depth x capture above 1 gain counts (True) or keep their counts (False).
    Returns the re-acquired counts (sparse) and library sizes."""
    x = sparse.csr_matrix(counts).astype(np.float64)
    if x.nnz and (x.data.min() < 0 or np.any(x.data != np.floor(x.data))):
        raise ValueError("simulate needs raw counts (non-negative integers)")
    n, g = x.shape
    total = np.asarray(x.sum(1)).ravel()
    L = total if library is None else np.asarray(library, dtype=np.float64)
    if L.shape != (n,) or np.any(L < total):
        raise ValueError("library needs one value per cell that is not below the sum of the counts")
    p = np.broadcast_to(np.asarray(depth, dtype=np.float64), (n,))
    if np.any(p <= 0) or np.any(p > 1):
        raise ValueError("depth must be above 0 and at most 1")
    if ambient < 0:
        raise ValueError("ambient must not be negative")
    f = np.ones(g) if log_capture is None else np.exp(np.asarray(log_capture, dtype=np.float64))
    if f.shape != (g,):
        raise ValueError("log_capture needs one value per gene")
    if profile is None:
        profile = np.asarray(x.multiply(1 / np.maximum(L, 1)[:, None]).sum(0)).ravel()
    profile = np.asarray(profile, dtype=np.float64)
    if profile.shape != (g,) or np.any(profile < 0) or not profile.sum() > 0:
        raise ValueError("profile needs one non-negative value per gene and a positive sum")
    profile = profile / profile.sum()

    rng = np.random.default_rng(seed)
    q = np.repeat(p, np.diff(x.indptr)) * f[x.indices]
    k = x.data.astype(np.int64)
    new = rng.binomial(k, np.minimum(1.0, q))
    if gain:
        new = new + rng.poisson(k * np.maximum(0.0, q - 1))
    y = sparse.csr_matrix((new.astype(np.float32), x.indices.copy(), x.indptr.copy()), shape=x.shape)
    L_new = np.asarray(y.sum(1)).ravel() + rng.binomial(np.rint(L - total).astype(np.int64), p)
    L_new = np.maximum(L_new, 1).astype(np.float64)
    if ambient > 0:
        blocks = []
        for b in range(0, n, 1024):
            a = rng.poisson(ambient * L_new[b:b + 1024, None] * profile[None, :])
            blocks.append(sparse.csr_matrix(a.astype(np.float32)))
        a = sparse.vstack(blocks).tocsr()
        y = (y + a).tocsr()
        L_new = L_new + np.asarray(a.sum(1)).ravel()
    y.eliminate_zeros()
    return y, L_new
