"""Bootstrap confidence intervals for the main comparisons (Supplementary material; CPU, from the shipped predictions only).
For each task, the difference in macro F1 between ReAcq and a comparison method is computed exactly as in Table 3 and Tables S4-S6
(per query: mean over seeds; then mean over the queries of the task; ReAcq, standard training and random gene dropout:
mean of the five model types; ReAcq for logistic regression = ReAcq-Match on the standard-trained model). Uncertainty: the
cells of every query are resampled with replacement (1,000 replicates), the same resample for all methods, models and seeds
(paired), and the whole computation is repeated; 95% percentile intervals. This captures the sampling of the evaluated cells,
not the variation between training seeds (three seeds enter every value). Scoring rules as in paper_data.score (lung: types
in the seed's training data; pancreas: types of the other two datasets).
The same replicates give the intervals of the macro F1 of every method (per task, and for the mean of the six tasks in Table 2:
replicate b of the mean = mean over the tasks of their replicates b; the tasks are resampled independently).
Output: results/analysis_bootstrap.json"""
import glob, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_data as pdd  # noqa: E402

A = ['vit', 'cnn', 'gst', 'mlp', 'linear']
NB = 1000
VIEWS = ['obs', '1/4', '1/8', '1k']
COMPARE = ('standard', 'dropout', 'scnym', 'singler', 'celltypist')
METHODS = ('reacq',) + COMPARE


def runs_of(t):
    """method -> list of run names whose mean is the method's value (five models or one tool)."""
    full = [pdd.RUNS[t][a]['m2'] if a == 'linear' and 'm2' in pdd.RUNS[t]['linear'] else pdd.RUNS[t][a]['m12'] for a in A]
    tools = dict(zip(('singler', 'celltypist', 'scnym'), pdd.BASE[t]))
    return dict(reacq=full, standard=[pdd.RUNS[t][a]['plain'] for a in A], dropout=[pdd.RUNS[t][a]['drop'] for a in A],
                **{k: [v] for k, v in tools.items()})


def load(t):
    """per query: y, and per (method, run) the list over seeds of (pred matrix [n, 4], keep mask)."""
    groups = pdd.TASKS[t]
    data = {}
    for g in groups:
        y0, per = None, {}
        for m, runs in runs_of(t).items():
            for run in runs:
                seeds = []
                for f in sorted(glob.glob(str(pdd.R / run / 'preds' / f'{g}-*.npz'))):
                    z = np.load(f); y = z['y'].astype(np.int64); P = z['pred'].astype(np.int64)
                    if y0 is None:
                        y0 = y
                    assert np.array_equal(y, y0), (run, g)       # same cells in the same order for every method
                    if 'trained' in z.files:
                        keep = z['trained'][y]
                    elif t == 'pancreas':
                        keep = np.isin(y, pdd.known(run, g, groups))
                    else:
                        keep = np.ones(len(y), bool)
                    seeds.append((P, keep.astype(np.float64)))
                assert seeds, (run, g)
                per[(m, run)] = seeds
        data[g] = (y0, per)
    return data


def macro_f1(y, p, w, K):
    cm = np.bincount(y * K + p, weights=w, minlength=K * K).reshape(K, K)
    tp, tr, pr = np.diag(cm), cm.sum(1), cm.sum(0)
    present = tr > 0
    return float(np.mean((2 * tp / np.maximum(1, tr + pr))[present]))


def values(t, data, weights):
    """method -> [4 views] macro F1 (task value) for one set of per-query cell weights."""
    out = {}
    for m, runs in runs_of(t).items():
        per_run = []
        for run in runs:
            per_g = []
            for g, (y, per) in data.items():
                w0 = weights[g]
                P0 = per[(m, run)]
                K = int(max(y.max(), max(P.max() for P, _ in P0)) + 1)
                per_g.append([np.mean([macro_f1(y, P[:, j], w0 * keep, K) for P, keep in P0]) for j in range(4)])
            per_run.append(np.mean(per_g, 0))
        out[m] = 100 * np.mean(per_run, 0)
    return out


def interval(point, reps):
    """{depth: value and 95% percentile interval} from the four point values and the replicates (NB x 4)."""
    return {V: dict(value=float(point[j]), lo=float(np.percentile(reps[:, j], 2.5)), hi=float(np.percentile(reps[:, j], 97.5)))
            for j, V in enumerate(VIEWS)}


def run_task(t):
    t0 = time.time()
    data = load(t)
    point = values(t, data, {g: np.ones(len(y)) for g, (y, _) in data.items()})
    # the point estimates must equal the values of the paper (paper_numbers.json)
    D = json.loads((pdd.ROOT / 'results/paper_numbers.json').read_text())
    ref = np.mean([D['tasks'][t][a]['m2' if a == 'linear' and 'm2' in D['tasks'][t]['linear'] else 'm12']['f1'] for a in A], 0)
    assert np.allclose(point['reacq'], ref, atol=1e-6), (t, point['reacq'], ref)
    assert np.allclose(point['scnym'], D['baselines'][t]['scnym']['f1'], atol=1e-6), t
    rng = np.random.default_rng(2026 + list(pdd.TASKS).index(t))
    boot, raw = [], []
    for b in range(NB):
        wts = {g: np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)).astype(np.float64) for g, (y, _) in data.items()}
        v = values(t, data, wts)
        boot.append({c: v['reacq'] - v[c] for c in COMPARE}); raw.append([v[m] for m in METHODS])
    res = {}
    for c in COMPARE:
        d = np.array([x[c] for x in boot])                  # NB x 4
        res[c] = {V: dict(diff=float(point['reacq'][j] - point[c][j]), lo=float(np.percentile(d[:, j], 2.5)),
                          hi=float(np.percentile(d[:, j], 97.5)))
                  for j, V in enumerate(VIEWS)}
    print(t, f'{time.time() - t0:.0f}s', flush=True)
    return t, res, np.array([point[m] for m in METHODS]), np.array(raw)      # methods x 4, NB x methods x 4


def main():
    with Pool(6) as pool:
        done = pool.map(run_task, list(pdd.TASKS))
    out = {t: res for t, res, _, _ in done}
    per_task = {t: {m: interval(p[i], b[:, i]) for i, m in enumerate(METHODS)} for t, _, p, b in done}
    P, B = np.mean([p for _, _, p, _ in done], 0), np.mean([b for _, _, _, b in done], 0)
    six = dict(macro_f1={m: interval(P[i], B[:, i]) for i, m in enumerate(METHODS)},
               reacq_minus={m: interval(P[0] - P[i], B[:, 0] - B[:, i]) for i, m in enumerate(METHODS) if i})
    meta = dict(replicates=NB, unit='cells within each query, resampled with replacement, paired across methods',
                interval='95% percentile', metric='macro F1 (%)', difference='ReAcq minus comparison method')
    (pdd.ROOT / 'results/analysis_bootstrap.json').write_text(json.dumps(dict(meta=meta, tasks=out, macro_f1=per_task, six_task_mean=six), indent=1))
    print('wrote results/analysis_bootstrap.json')


if __name__ == '__main__':
    main()
