"""Single source of truth for the manuscript: collects every number used by figures and tables into
results/paper_numbers.json (overall accuracy, macro precision, macro recall and macro F1 in %, four depths, mean over seeds
then over cohorts/studies; unrounded)."""
import glob, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'runs'
TASKS = {
    'liver': ['Edinburgh', 'Narmada', 'Watson', 'Guilliams', 'Thomann', 'AdultT0', 'AdultT1', 'Child'],
    'pancreas': ['Baron', 'Segerstolpe', 'Lawlor'],
    'pbmc': ['DropSeq', 'inDrops', 'SeqWell', 'CELSeq2', 'SmartSeq2'],
    'cells': ['AndrewsCell'], 'nuclei': ['AndrewsNucleus'],
    'lung': ['Krasnow_2020', 'Seibold_2020', 'Lafyatis_Rojas_2019', 'Teichmann_Meyer_2019', 'Barbry_Leroy_2020'],
}
ARCH = ['vit', 'cnn', 'gst', 'mlp', 'linear']
# run names per task, arch and configuration (plain = standard training, drop = random gene dropout, m1, m12)
RUNS = {
    'liver': {a: dict(plain=f'G_{a}_fixed', drop=f'G_{a}_drop', m1=f'N_{a}_m1_c', m12=f'V_{a}_m12_c') for a in ARCH},
    'pancreas': {a: dict(plain=f'PG_{a}_fixed', drop=f'PG_{a}_drop', m1=f'N_{a}_m1_p', m12=f'V_{a}_m12_p') for a in ARCH},
    'pbmc': {a: dict(plain=f'R_{a}_plain_pbmc', drop=f'R_{a}_drop_pbmc', m1=f'R_{a}_m1_pbmc', m12=f'R_{a}_m12_pbmc') for a in ARCH},
    'cells': {a: dict(plain=f'R_{a}_plain_and', drop=f'R_{a}_drop_and', m1=f'R_{a}_m1_and', m12=f'R_{a}_m12_and') for a in ARCH},
    'nuclei': {a: dict(plain=f'R_{a}_plain_and', drop=f'R_{a}_drop_and', m1=f'R_{a}_m1_and', m12=f'R_{a}_m12_and') for a in ARCH},
    'lung': {a: dict(plain=f'L_{a}_plain_c', drop=f'L_{a}_drop_c', m1=f'L_{a}_m1_c', m12=f'L_{a}_m12_c') for a in ARCH},
}
# other run names: ViT on liver and pancreas; logistic regression: ReAcq-Match on the standard-trained model (m2)
RUNS['liver']['vit'].update(plain='L_fixed', drop='L_drop')
RUNS['pancreas']['vit'].update(plain='P_fixed', drop='P_drop')
for t, name in (('liver', 'V_linear_plain_c'), ('pancreas', 'V_linear_plain_p'), ('pbmc', 'R_linear_plainm2_pbmc'),
                ('cells', 'R_linear_plainm2_and'), ('nuclei', 'R_linear_plainm2_and'), ('lung', 'L_linear_plainm2_c')):
    RUNS[t]['linear']['m2'] = name
BASE = {'liver': ('base_singler', 'base_celltypist', 'base_scnym'),
        'pancreas': ('base_singler_pancreas', 'base_celltypist_pancreas', 'base_scnym_pancreas'),
        'pbmc': ('base_singler_pbmc', 'base_celltypist_pbmc', 'base_scnym_pbmc'),
        'cells': ('base_singler_andrews', 'base_celltypist_andrews', 'base_scnym_andrews'),
        'nuclei': ('base_singler_andrews', 'base_celltypist_andrews', 'base_scnym_andrews'),
        'lung': ('base_singler_lung', 'base_celltypist_lung', 'base_scnym_lung')}
EXTRA = {'liver_ablation': {a: dict(m1=f'N_{a}_m1_c', m12=f'V_{a}_m12_c',
                                    no_query=f'V_{a}_noquery_c', plain_base=f'V_{a}_plain_c')
                            for a in ('mlp', 'vit', 'gst', 'cnn')}}
for a in ('mlp', 'vit', 'gst', 'cnn'):   # ReAcq-Rand range through the ReAcq-Match operator (only the parameters differ)
    EXTRA['liver_ablation'][a]['fixed_params_same_operator'] = f'V_{a}_fixedop_c'
for a in ('mlp', 'vit'):   # self-training; ReAcq-Match components: depth only, depth + capture (no ambient); the full method is m12
    EXTRA['liver_ablation'][a].update(self_training=f'V_{a}_self_c', depth_only=f'V_{a}_depth_c', depth_capture=f'V_{a}_depthcap_c')
# Supplementary S12: ReAcq-Match variants under real technology shifts (MLP and ViT); runs carry both Andrews groups
REAL = {'pbmc': 'pbmc', 'cells': 'and', 'nuclei': 'and'}
EXTRA['real_variants'] = {t: {a: dict(standard=f'R_{a}_plain_{tag}', m1=f'R_{a}_m1_{tag}', plain_base=f'R_{a}_plainm2_{tag}',
                                      depth_only=f'R_{a}_depth_{tag}', depth_capture=f'R_{a}_depthcap_{tag}',
                                      self_training=f'R_{a}_self_{tag}', m12=f'R_{a}_m12_{tag}')
                              for a in ('mlp', 'vit')} for t, tag in REAL.items()}
# Supplementary S13 (why ReAcq-Rand costs a linear model accuracy): consistency weight sweep, liver cohorts.
# lambda 0 = cross-entropy on both views without the consistency term (arm 'ce'); lambda 0.5 = ReAcq-Rand.
EXTRA['lambda_liver'] = {a: {'0': f'G_{a}_ce', '0.1': f'X_{a}_lam0.1_c', '0.25': f'X_{a}_lam0.25_c', '0.5': f'N_{a}_m1_c',
                             '1': f'X_{a}_lam1.0_c', '2': f'X_{a}_lam2.0_c'} for a in ('linear', 'mlp')}


def known(run, g, groups):
    """Leave-one-dataset-out tasks without a stored training mask (pancreas): the types that occur in the true labels of the
    other datasets of the task, which together form the training set of the model tested on g."""
    ys = [np.load(f)['y'] for h in groups if h != g for f in sorted(glob.glob(str(R / run / 'preds' / f'{h}-*.npz')))[:1]]
    return np.unique(np.concatenate(ys))


def score(run, groups, lodo=False):
    """Macro F1, overall accuracy, macro precision and macro recall per view in %, averaged over seeds per group, then over
    groups; None if missing. Macro values: unweighted mean over the cell types present in the true labels; the precision of a
    type that is never predicted is 0.
    Cells of types absent from training are not scored (lung: stored mask `trained`; pancreas: `known`). Values are kept
    unrounded; tables, figures and text round only when printing."""
    f1s, accs, pres, recs = [], [], [], []
    for g in groups:
        fs = sorted(glob.glob(str(R / run / 'preds' / f'{g}-*.npz')))
        if not fs:
            return None
        a, f, pr, re = [], [], [], []
        for p in fs:
            z = np.load(p); P, y = z['pred'], z['y']
            if 'trained' in z.files:
                keep = z['trained'][y]
            elif lodo:
                keep = np.isin(y, known(run, g, groups))
            else:
                keep = np.ones(len(y), bool)
            P, y = P[keep], y[keep]
            a.append([(P[:, j] == y).mean() for j in range(P.shape[1])])
            row, rowp, rowr = [], [], []
            for j in range(P.shape[1]):
                cs, ps, rs = [], [], []
                for c in np.unique(y):
                    tp = np.sum((y == c) & (P[:, j] == c)); fp = np.sum((y != c) & (P[:, j] == c)); fn = np.sum((y == c) & (P[:, j] != c))
                    cs.append(2 * tp / max(1, 2 * tp + fp + fn)); ps.append(tp / max(1, tp + fp)); rs.append(tp / max(1, tp + fn))
                row.append(np.mean(cs)); rowp.append(np.mean(ps)); rowr.append(np.mean(rs))
            f.append(row); pr.append(rowp); re.append(rowr)
        f1s.append(np.mean(f, 0)); accs.append(np.mean(a, 0)); pres.append(np.mean(pr, 0)); recs.append(np.mean(re, 0))
    return dict(f1=(np.mean(f1s, 0) * 100).tolist(), acc=(np.mean(accs, 0) * 100).tolist(),
                precision=(np.mean(pres, 0) * 100).tolist(), recall=(np.mean(recs, 0) * 100).tolist(),
                per_group={g: (v * 100).tolist() for g, v in zip(groups, f1s)})


def complete(run, groups, seeds=(17, 37, 71)):
    return all((R / run / 'preds' / f'{g}-{s}.npz').exists() for g in groups for s in seeds)


def build():
    """Every value of the paper's results tables and figures, recomputed from per-cell predictions."""
    out = {'tasks': {}, 'baselines': {}, 'extra': {}}
    for t, arch in RUNS.items():
        for a, cfgs in arch.items():
            for c, run in cfgs.items():
                out['tasks'].setdefault(t, {}).setdefault(a, {})[c] = dict(run=run, **(score(run, TASKS[t], t == 'pancreas') or {}))
        for run in BASE[t]:
            out['baselines'].setdefault(t, {})[run.split('_')[1]] = dict(run=run, **(score(run, TASKS[t], t == 'pancreas') or {}))
    for k, arch in EXTRA.items():
        if k == 'real_variants':
            continue
        for a, cfgs in arch.items():
            for c, run in cfgs.items():
                ok = complete(run, TASKS['liver'])
                out['extra'].setdefault(k, {}).setdefault(a, {})[c] = dict(run=run, **((score(run, TASKS['liver']) if ok else None) or {}))
    for t, arch in EXTRA['real_variants'].items():   # keyed by task (PBMC technologies, Andrews cells, Andrews nuclei)
        for a, cfgs in arch.items():
            for c, run in cfgs.items():
                ok = complete(run, TASKS[t])
                out['extra'].setdefault('real_variants', {}).setdefault(t, {}).setdefault(a, {})[c] = dict(
                    run=run, **((score(run, TASKS[t]) if ok else None) or {}))
    for name in ('analysis_linear', 'bench_time'):
        p = ROOT / 'results' / f'{name}.json'
        out[name] = json.loads(p.read_text()) if p.exists() else None
    return out


def main():
    out = build()
    (ROOT / 'results' / 'paper_numbers.json').write_text(json.dumps(out, indent=1))
    for t in out['tasks']:
        for a in out['tasks'][t]:
            print(t, a, {c: v.get('f1') for c, v in out['tasks'][t][a].items()})


if __name__ == '__main__':
    main()
