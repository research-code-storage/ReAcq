"""Gene capture estimated by ReAcq-Match for the Andrews liver nuclei and whole cells (paper Section 3.5, Fig. 6F), compared
with capture ratios computed from the true labels.
The estimation step is run exactly as in analysis_measurement_map.py (MLP ReAcq-Rand model, seed 17,
observed depth). For every panel gene expressed in the reference (mean above one count per 10^4):
  est_nuc, est_cell   estimated log relative capture of the nuclei / whole cells versus the MacParland reference
                      (posterior mean, centered on the median over expressed genes; no query labels)
  lab_nuc, lab_cell   the same quantity from the TRUE labels: per class with >= 20 cells in both datasets, the log ratio of
                      class-mean counts per 10^4 ((m_q + 0.1) / (m_ref + 0.1)), averaged over classes with weights
                      min(n_q, n_ref), centered on the median over expressed genes
  lab_nuc_vs_cell     nuclei versus whole cells of the same three donors from the true labels (same pooling)
Pearson correlations between the estimates and the values from the true labels; the ten genes with the lowest estimated capture in
the nuclei with the reference class that expresses them most.
Needs the expression caches (ReAcq_data.zip). Output: results/analysis_capture_genes.json"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmap as rm

VEC = dict(model='mlp', arm='D', batch=160, lr=0.001, wd=0.01, gene_mask=0.25, pretrain='none', steps=600)
MIN_CELLS = 20


def class_means(e):
    """counts per 10^4 per class (K x G) and cells per class."""
    k = e['counts']; L = e['library']; y = e['y']
    cpr = k.multiply(1e4 / L[:, None]).tocsr()
    m = np.zeros((rm.K, k.shape[1])); n = np.bincount(y, minlength=rm.K)
    for c in range(rm.K):
        if n[c]:
            m[c] = np.asarray(cpr[y == c].mean(0)).ravel()
    return m, n


def label_ratio(a, b, expressed):
    (ma, na), (mb, nb) = a, b
    ok = (na >= MIN_CELLS) & (nb >= MIN_CELLS)
    w = np.minimum(na, nb) * ok
    lr = np.log((ma + 0.1) / (mb + 0.1))
    r = (w[:, None] * lr).sum(0) / w.sum()
    return r - np.median(r[expressed])


def main():
    torch.set_num_threads(16)
    cfg = {**rm.DEFAULT, **VEC}
    src = rm.load_group(rm.SOURCE); tree = rm.get_tree()
    model = rm.fit_one(cfg, tree, src, np.arange(len(src['y'])), 17)
    genes = list(tree.genes)
    cpr = (rm.CTX['k'] / rm.CTX['L'][:, None]).cpu().numpy()
    expressed = cpr.mean(0) * 1e4 > 1.0
    ref = class_means(src)
    out = dict(genes=[genes[i] for i in np.flatnonzero(expressed)], n_expressed=int(expressed.sum()))
    data = {}
    for g, key in (('AndrewsNucleus', 'nuc'), ('AndrewsCell', 'cell')):
        e = rm.load_group(g)
        info = rm.identify(model, e['counts'], e['library'], cfg)
        data[key] = class_means(e)
        est = info['eta_mu'].cpu().numpy()
        out[f'est_{key}'] = est[expressed].tolist()
        out[f'lab_{key}'] = label_ratio(data[key], ref, expressed)[expressed].tolist()
    out['lab_nuc_vs_cell'] = label_ratio(data['nuc'], data['cell'], expressed)[expressed].tolist()
    E = {k: np.array(out[k]) for k in ('est_nuc', 'est_cell', 'lab_nuc', 'lab_cell', 'lab_nuc_vs_cell')}
    pairs = {'nuc': (E['est_nuc'], E['lab_nuc']), 'cell': (E['est_cell'], E['lab_cell']),
             'nuc_minus_cell': (E['est_nuc'] - E['est_cell'], E['lab_nuc_vs_cell'])}
    out['corr'] = {k: dict(pearson=float(stats.pearsonr(a, b)[0]), n=int(len(a))) for k, (a, b) in pairs.items()}
    top_class = ref[0].argmax(0)[expressed]
    order = np.argsort(E['est_nuc'])
    row = lambda i: dict(gene=out['genes'][i], est_nuc=float(E['est_nuc'][i]), lab_nuc=float(E['lab_nuc'][i]),
                         lab_nuc_vs_cell=float(E['lab_nuc_vs_cell'][i]),
                         top_ref_class=rm.NAMES[int(top_class[i])])
    out['lowest_nuc'] = [row(i) for i in order[:10]]
    print(json.dumps(out['corr'], indent=1))
    for r in out['lowest_nuc']:
        print('low ', r)
    (rm.ROOT / 'results' / 'analysis_capture_genes.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
