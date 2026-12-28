"""Per-donor readout (Fig. 5B, Table S10), confusion matrices of the liver nuclei (Fig. 6D-E) and the
composition of the Seibold 2020 cells (Supplementary Section S7) (CPU only; reads runs/<run>/preds/*.npz).
Cell type proportion error per donor (main text, Section 2.5): for each of the 39 donors, total-variation distance
   0.5 * sum_c |p_true(c) - p_pred(c)|, averaged over seeds; reported per donor for standard training and the full method,
   with the share of donors whose error is lower under the full method. Values are unrounded (rounded only when printed).
Output: results/analysis_paper_extra.json"""
import glob, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_data as pdd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LUNG = ['Krasnow_2020', 'Seibold_2020', 'Lafyatis_Rojas_2019', 'Teichmann_Meyer_2019', 'Barbry_Leroy_2020']
LUNG_RUNS = {a: (f'L_{a}_plain_c', f'L_{a}_m12_c') for a in ('vit', 'cnn', 'gst', 'mlp')} | \
            {'linear': ('L_linear_plain_c', 'L_linear_plainm2_c')}


def files(run, g):
    return sorted(glob.glob(str(ROOT / 'runs' / run / 'preds' / f'{g}-*.npz')))


def donor_tvd(run, groups):
    """dict 'group|donor' -> [obs, 1/4, 1/8, 1k] TVD (%), mean over seeds."""
    out = {}
    for g in groups:
        per = {}
        for f in files(run, g):
            z = np.load(f); P, y, d = z['pred'], z['y'], z['donor']
            keep = z['trained'][y] if 'trained' in z.files else np.ones(len(y), bool)
            K = int(max(P.max(), y.max())) + 1
            for dn in np.unique(d[keep]):
                m = keep & (d == dn)
                pt = np.bincount(y[m], minlength=K) / m.sum()
                per.setdefault(str(dn), []).append(
                    [0.5 * np.abs(pt - np.bincount(P[m, j].clip(0), minlength=K) / m.sum()).sum() for j in range(P.shape[1])])
        for dn, v in per.items():
            out[f'{g}|{dn}'] = (100 * np.mean(v, 0)).tolist()
    return out


def main():
    res = {'donors_lung': {}}
    for a, (std, full) in LUNG_RUNS.items():
        s, f = donor_tvd(std, LUNG), donor_tvd(full, LUNG)
        keys = sorted(set(s) & set(f))
        S, F = np.array([s[k] for k in keys]), np.array([f[k] for k in keys])
        res['donors_lung'][a] = dict(runs=[std, full], donors=keys, standard=S.tolist(), full=F.tolist(),
                                     n=len(keys), n_lower=(F < S).sum(0).tolist(), share_lower=(100 * (F < S).mean(0)).tolist(),
                                     mean_standard=S.mean(0).tolist(), mean_full=F.mean(0).tolist())
        print('donors', a, len(keys), res['donors_lung'][a]['share_lower'], flush=True)
    # Seibold 2020 (lung): composition of the scored cells (Supplementary Section S7)
    z = np.load(files('L_mlp_plain_c', 'Seibold_2020')[0]); y = z['y'][z['trained'][z['y']]]
    n = np.bincount(y); n = n[n > 0]
    res['seibold'] = dict(types=int(len(n)), types_below_10_cells=int((n < 10).sum()), largest_type_share=float(n.max() / n.sum()))
    res['nuclei_confusion'] = nuclei_confusion()
    (ROOT / 'results' / 'analysis_paper_extra.json').write_text(json.dumps(res, indent=1))


A5 = ['vit', 'cnn', 'gst', 'mlp', 'linear']


def reacq_run(t, a):
    """ReAcq run of model a in task t (logistic regression: ReAcq-Match on the standard-trained model), as in the tables."""
    return pdd.RUNS[t][a]['m2'] if a == 'linear' and 'm2' in pdd.RUNS[t]['linear'] else pdd.RUNS[t][a]['m12']


def nuclei_confusion():
    """Andrews nuclei (Fig. 6D-E, Section 3.5): row-normalized confusion matrices (%) at one-eighth depth for
    standard training and ReAcq, mean over the five model types and three seeds; rows: true type
    (types present in the nuclei), columns: predicted type (all reference classes). The diagonal is the recall per type."""
    g = 'AndrewsNucleus'
    y = np.load(files(pdd.RUNS['nuclei']['mlp']['plain'], g)[0])['y']
    K = max(int(y.max()) + 1, 10)
    present = [c for c in range(K) if (y == c).any()]

    def conf(run, j):
        M = []
        for f in files(run, g):
            z = np.load(f); P, yy = z['pred'], z['y']
            M.append([[100 * np.mean(P[yy == c, j] == d) for d in range(K)] for c in present])
        return np.mean(M, 0)
    runs = dict(standard={a: pdd.RUNS['nuclei'][a]['plain'] for a in A5}, reacq={a: reacq_run('nuclei', a) for a in A5})
    out = dict(present=present, cells=[int((y == c).sum()) for c in present], views=['1/8'])
    for k, rr in runs.items():
        out[k] = {'1/8': np.mean([conf(rr[a], 2) for a in A5], 0).tolist()}
    print('nuclei_confusion recall 1/8', {k: [round(out[k]['1/8'][i][c], 1) for i, c in enumerate(present)] for k in runs}, flush=True)
    return out


if __name__ == '__main__':
    main()
