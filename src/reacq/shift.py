"""Estimation step of ReAcq-Match: measurement parameters of an unlabeled query relative to the reference (Eqs. 3, 4, S1-S3)."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F


@dataclass
class Estimate:
    """Estimated parameters as tensors, used by the adaptation."""
    library: torch.Tensor           # library sizes of the query cells
    profile: torch.Tensor           # ambient RNA profile of the query over the panel
    ambient: float                  # excess ambient RNA level
    log_capture: torch.Tensor       # posterior mean of the log gene capture, centered on the median gene
    log_capture_sd: torch.Tensor    # posterior standard deviation
    expressed: torch.Tensor         # genes expressed in the reference (above 1 count per 10,000 on average)
    confident_share: float
    types_capture: int
    types_ambient: int


@dataclass
class MeasurementShift:
    """Estimated measurement shift of a query relative to the reference.

    library_size_ratio: median library size of the query divided by that of the reference.
    ambient: excess ambient RNA level (level of the query minus level of the reference, not below 0).
    genes: one row per panel gene with the estimated log gene capture (`log_capture`; negative = captured less well than in
        the reference, relative to the median gene), its standard deviation (`sd`) and whether the reference expresses the
        gene (`expressed`). The values are missing for genes that the query data do not contain.
    confident_share: share of query cells with a confident pseudo-label.
    types_capture, types_ambient: number of cell types that entered the two estimates."""
    library_size_ratio: float
    ambient: float
    genes: pd.DataFrame
    confident_share: float
    types_capture: int
    types_ambient: int

    @property
    def capture_sd(self):
        """Standard deviation of the estimated log gene capture over the genes expressed in the reference."""
        v = self.genes.log_capture[self.genes.expressed].dropna()
        return float(np.std(v)) if len(v) else float("nan")

    def summary(self):
        return dict(library_size_ratio=self.library_size_ratio, capture_sd=self.capture_sd, excess_ambient=self.ambient,
                    confident_share=self.confident_share, cell_types_capture=self.types_capture,
                    cell_types_ambient=self.types_ambient)


def _ambient_level(mean_share, profile, absent, n_cells, s):
    """Ambient RNA level (Eq. 3): per cell type, a low quantile of (mean share of a gene) / (its share in the pooled profile)
    over the abundant genes that the type does not express; median over the cell types."""
    abundant = profile >= torch.quantile(profile, 0.9)
    values = []
    for c in range(len(n_cells)):
        genes = absent[c] & abundant
        if n_cells[c] >= s.min_cells and genes.sum() >= 5:
            values.append(torch.quantile(mean_share[c, genes] / profile[genes], s.ambient_quantile))
    level = float(torch.stack(values).median()) if values else 0.0
    return min(s.max_ambient_estimate, level), len(values)


@torch.no_grad()
def estimate(logits, query, ref, s):
    """logits: predictions of the trained classifier for all query cells. Labels of the query are never used."""
    n_types = logits.shape[1]
    conf, y = F.softmax(logits, 1).max(1)
    use = (conf >= s.confidence).float()
    G = query.n_genes
    dev = logits.device
    # sums over the confident query cells of each cell type: counts per 10,000, cells, counts, library sizes
    sum_q = torch.zeros(n_types, G, device=dev)
    n_q = torch.zeros(n_types, device=dev)
    counts_q = torch.zeros(n_types, G, device=dev)
    library_q = torch.zeros(n_types, device=dev)
    pooled = torch.zeros(G, device=dev)
    for b in range(0, len(query), 4096):
        k, L = query.batch(slice(b, b + 4096))
        one_hot = F.one_hot(y[b:b + 4096].long(), n_types).float() * use[b:b + 4096, None]
        sum_q += one_hot.T @ (k / L[:, None] * 1e4)
        n_q += one_hot.sum(0)
        pooled += (k / L[:, None]).sum(0)
        counts_q += one_hot.T @ k
        library_q += one_hot.T @ L
    profile_q = pooled / pooled.sum()
    mean_q = sum_q / n_q.clamp_min(1)[:, None]

    share = ref.k / ref.L[:, None]
    cp10k = share * 1e4
    one_hot = F.one_hot(ref.y, n_types).float()
    n_r = one_hot.sum(0)
    mean_r = (one_hot.T @ cp10k) / n_r.clamp_min(1)[:, None]
    share_r = (one_hot.T @ share) / n_r.clamp_min(1)[:, None]
    profile_r = share.sum(0)
    profile_r = profile_r / profile_r.sum()
    absent = share_r < 0.05 * share_r.max(0).values[None, :]    # genes that a cell type does not express

    # ambient RNA level of the query and of the reference
    rho_q, types_ambient = _ambient_level(mean_q / 1e4, profile_q, absent, n_q, s)
    rho_r, _ = _ambient_level(mean_r / 1e4, profile_r, absent, n_r, s)
    mean_q = (mean_q - rho_q * 1e4 * profile_q[None, :]).clamp_min(0)
    counts_q = (counts_q - rho_q * library_q[:, None] * profile_q[None, :]).clamp_min(0)
    if rho_r > 0:
        mean_r = (mean_r - rho_r * 1e4 * profile_r[None, :]).clamp_min(0)

    # gene capture: log expression ratio per cell type, random-effects pooling over the cell types, prior of ReAcq-Rand
    ok = (n_q >= s.min_cells) & (n_r >= s.min_cells)
    d = torch.log((mean_q + 0.1) / (mean_r + 0.1))
    v = 1 / (counts_q + .5) + 1 / (one_hot.T @ ref.k + .5)
    w = ok[:, None].float() / v
    sw = w.sum(0).clamp_min(1e-9)
    Q = (w * (d - (w * d).sum(0) / sw) ** 2).sum(0)
    tau2 = ((Q - (ok.sum().float() - 1)) / (sw - (w ** 2).sum(0) / sw).clamp_min(1e-9)).clamp_min(0)
    w = ok[:, None].float() / (v + tau2)
    mean = (w * d).sum(0) / w.sum(0).clamp_min(1e-9)
    se2 = 1 / w.sum(0).clamp_min(1e-9)
    prior = s.capture_sd ** 2
    post = mean * prior / (prior + se2)
    post_sd = torch.sqrt(prior * se2 / (prior + se2))
    expressed = cp10k.mean(0) > 1.0
    center = post[expressed] if expressed.any() else post
    post = (post - center.median()).clamp(s.capture_min, s.capture_max)
    return Estimate(library=query.L_tensor(), profile=profile_q, ambient=max(0.0, rho_q - rho_r), log_capture=post,
                    log_capture_sd=post_sd, expressed=expressed, confident_share=float(use.mean()),
                    types_capture=int(ok.sum()), types_ambient=types_ambient)


def report(e, genes, measured, ref_library):
    """Turn an Estimate into the MeasurementShift returned to the user. measured: panel genes contained in the query data."""
    table = pd.DataFrame(dict(log_capture=e.log_capture.cpu().numpy(), sd=e.log_capture_sd.cpu().numpy(),
                              expressed=e.expressed.cpu().numpy()), index=pd.Index(genes, name="gene"))
    table.loc[~np.asarray(measured), ["log_capture", "sd"]] = np.nan
    ratio = float(np.median(e.library.cpu().numpy()) / np.median(ref_library))
    return MeasurementShift(library_size_ratio=ratio, ambient=e.ambient, genes=table, confident_share=e.confident_share,
                            types_capture=e.types_capture, types_ambient=e.types_ambient)
