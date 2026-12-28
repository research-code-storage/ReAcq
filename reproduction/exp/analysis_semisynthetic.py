"""Semi-synthetic check of the estimation step of ReAcq-Match against known measurement parameters (Supplementary Section S4).
For each MacParland donor in turn, a ReAcq-Rand MLP (seed 17) is trained on the other four donors; the cells of
the held-out donor are then re-measured with known parameters through AcqSim, Eq. (1) (u = 1):
    depth p in {1, 1/2, 1/4};  log gene capture log f_g ~ N(0, s^2), centered on its median, s in {0, 0.5, 1};
    ambient RNA level rho in {0, 0.02, 0.05} with the pooled profile of the held-out cells.
The estimation step of ReAcq-Match (rmap.identify) is applied to each re-measured query, and its estimates are compared with the
known values: Pearson correlation and regression slope between estimated and true log gene capture over the genes expressed in
the reference (both centered on their median over these genes), and the estimated excess ambient RNA level versus the true one.
There is no biological difference between the held-out donor's cells and the training cells beyond donor variation.
CPU, a few minutes. Output: results/analysis_semisynthetic.json"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from scipy import sparse
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmap as rm

VEC = dict(model='mlp', arm='D', batch=160, lr=0.001, wd=0.01, gene_mask=0.25, pretrain='none', steps=600)
DEPTH = (1.0, 0.5, 0.25)
CAPTURE = (0.0, 0.5, 1.0)
AMBIENT = (0.0, 0.02, 0.05)


def remeasure(k, L, p, s, rho, rng):
    """Known re-measurement of counts k (cells x genes, numpy) with library L (Eq. 1, u = 1)."""
    G = k.shape[1]
    z = rng.normal(0, s, G) if s > 0 else np.zeros(G)
    logf = z - np.median(z)
    q = p * np.exp(logf)[None, :]
    kk = rng.binomial(k.astype(np.int64), np.minimum(1.0, q)) + rng.poisson(k * np.maximum(0.0, q - 1.0))
    rest = np.maximum(0, np.rint(L - k.sum(1))).astype(np.int64)
    L1 = kk.sum(1) + rng.binomial(rest, p)
    if rho > 0:
        prof = (k / L[:, None]).sum(0); prof = prof / prof.sum()
        add = rng.poisson(rho * L1[:, None] * prof[None, :])
        kk = kk + add; L1 = L1 + add.sum(1)
    return kk.astype(np.float32), np.maximum(L1, 1).astype(np.float64), logf


def main():
    torch.set_num_threads(16)
    cfg = {**rm.DEFAULT, **VEC}
    src = rm.load_group(rm.SOURCE); tree = rm.get_tree()
    out = {'conditions': [], 'settings': dict(depth=DEPTH, capture_sd=CAPTURE, ambient=AMBIENT, seed=17)}
    for d in range(len(src['donors'])):
        tr = np.flatnonzero(src['donor'] != d); te = np.flatnonzero(src['donor'] == d)
        model = rm.fit_one(cfg, tree, src, tr, 17)
        expressed = (rm.CTX['k'] / rm.CTX['L'][:, None]).mean(0).cpu().numpy() * 1e4 > 1.0
        k0 = src['counts'][te].toarray(); L0 = src['library'][te]
        rng = np.random.default_rng(1000 + d)
        for p in DEPTH:
            for s in CAPTURE:
                for rho in AMBIENT:
                    k, L, logf = remeasure(k0, L0, p, s, rho, rng)
                    info = rm.identify(model, sparse.csr_matrix(k), L, cfg)
                    est = info['eta_mu'].cpu().numpy()[expressed]
                    tru = logf[expressed] - np.median(logf[expressed])
                    est = est - np.median(est)
                    r = float(np.corrcoef(est, tru)[0, 1]) if s > 0 else None
                    slope = float(np.polyfit(tru, est, 1)[0]) if s > 0 else None
                    row = dict(donor=d, depth=p, capture_sd=s, ambient=rho, capture_r=r, capture_slope=slope,
                               ambient_est=float(info['rho']),
                               cells=int(len(te)), **info['_diag'])
                    out['conditions'].append(row)
                    print(json.dumps(row), flush=True)
    C = out['conditions']
    summ = {}
    for p in DEPTH:
        cap = {str(s): float(np.mean([c['capture_r'] for c in C if c['depth'] == p and c['capture_sd'] == s]))
               for s in CAPTURE if s > 0}
        slope = {str(s): float(np.mean([c['capture_slope'] for c in C if c['depth'] == p and c['capture_sd'] == s]))
                 for s in CAPTURE if s > 0}
        amb = {str(a): float(np.mean([c['ambient_est'] for c in C if c['depth'] == p and c['ambient'] == a])) for a in AMBIENT}
        summ[str(p)] = dict(capture_r=cap, capture_slope=slope, ambient_est=amb)
    out['summary'] = summ
    (rm.ROOT / 'results' / 'analysis_semisynthetic.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
