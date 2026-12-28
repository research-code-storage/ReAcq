"""Why ReAcq-Rand costs logistic regression accuracy (Supplementary Section S13).

For logits z = W x + b, the consistency term of Eq. (2) is (lambda / K) ||P W (x - x')||^2 with the class-centering matrix
P = I - 1 1^T / K, i.e. a penalty on the weights W that grows with the change of the features under re-acquisition.
Output: results/analysis_linear.json, per training seed:
  spearman_noise_vs_F        Spearman correlation over the panel genes between the mean squared change of a feature under
                             re-acquisition (all reference cells, 8 re-acquisitions) and the ANOVA F statistic of the gene
  spearman_noise_vs_shrink   Spearman correlation of the same change with the weight ratio (ReAcq-Rand / standard training; genes
                             with the 10% smallest standard weight norms excluded)
  penalty_exact_*            E ||P W (x' - x)||^2 for standard training and ReAcq-Rand (Monte Carlo over reference cells drawn
                             with the training weights n_c^-1/2 and over re-acquisitions)
CPU: CUDA_VISIBLE_DEVICES= python exp/analysis_linear.py (needs the expression caches)."""
import json, sys
from pathlib import Path
import numpy as np
import torch
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmap as rm

CFG = {**rm.DEFAULT, **dict(model='linear', batch=160, lr=0.001, wd=0.01, gene_mask=0.25, pretrain='none', steps=600)}


@torch.no_grad()
def feature_change(model, k, L, seed, reps=8):
    """Mean squared change of every feature under re-acquisition, and the features of the original cells."""
    sim = torch.Generator(device=rm.D).manual_seed(seed)
    ret = torch.tensor(CFG['retention'], device=rm.D)
    x = model.feats(k, L)
    acc = torch.zeros(k.shape[1], device=rm.D)
    for _ in range(reps):
        kk, LL = rm.acquire(k, L, rm.draw_retention(L, CFG, ret, sim), CFG, sim)
        acc += ((model.feats(kk, LL) - x) ** 2).mean(0)
    return (acc / reps).cpu().numpy(), x.cpu().numpy()


@torch.no_grad()
def exact_penalty(Ws, model, k, L, y, seed, reps=64, batch=160):
    """E ||P W (x' - x)||^2 over mini-batches drawn as in training."""
    sim = torch.Generator(device=rm.D).manual_seed(seed + 1)
    gen = torch.Generator(device=rm.D).manual_seed(seed + 2)
    ret = torch.tensor(CFG['retention'], device=rm.D)
    w = torch.bincount(y, minlength=rm.K)[y].float().rsqrt()
    P = torch.eye(rm.K, device=rm.D) - 1 / rm.K
    PW = {n: P @ torch.as_tensor(W, device=rm.D) for n, W in Ws.items()}
    acc = {n: 0. for n in Ws}
    for _ in range(reps):
        ix = torch.multinomial(w, batch, replacement=True, generator=gen)
        kb, Lb = k[ix], L[ix]
        kk, LL = rm.acquire(kb, Lb, rm.draw_retention(Lb, CFG, ret, sim), CFG, sim)
        d = model.feats(kk, LL) - model.feats(kb, Lb)
        torch.rand(d.shape, device=rm.D, generator=gen)      # not used; keeps the random numbers of the shipped values
        for n in Ws:
            acc[n] += float((d @ PW[n].T).square().sum(1).mean()) / reps
    return acc


def main():
    src = rm.load_group(rm.SOURCE)
    tree = rm.get_tree()
    out = {}
    for seed in (17, 37, 71):
        std, rand = (rm.fit_one({**CFG, 'arm': arm}, tree, src, np.arange(len(src['y'])), seed) for arm in ('fixed', 'D'))
        k, L, y = rm.CTX['k'], rm.CTX['L'], rm.CTX['y']
        v, x = feature_change(std, k, L, seed)
        W0 = std.lin.weight.detach().cpu().numpy(); W1 = rand.lin.weight.detach().cpu().numpy()
        yy = y.cpu().numpy()
        F_stat = np.nan_to_num(stats.f_oneway(*[x[yy == c] for c in np.unique(yy)]).statistic)
        n0 = np.linalg.norm(W0, axis=0); n1 = np.linalg.norm(W1, axis=0)
        ok = n0 > np.quantile(n0, 0.1)
        pen = exact_penalty({'standard': W0, 'module1': W1}, std, k, L, y, seed)
        out[seed] = dict(spearman_noise_vs_shrink=float(stats.spearmanr(v[ok], n1[ok] / n0[ok]).correlation),
                         spearman_noise_vs_F=float(stats.spearmanr(v, F_stat).correlation),
                         **{f'penalty_exact_{n}': p for n, p in pen.items()})
        print(seed, json.dumps(out[seed]), flush=True)
    (rm.ROOT / 'results' / 'analysis_linear.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
