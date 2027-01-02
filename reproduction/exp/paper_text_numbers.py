"""Every number quoted in the text of the manuscript (abstract, Sections 1 and 3 to 5) and of the Supplementary Sections,
recomputed from the result files.
Inputs: results/paper_numbers.json, results/analysis_measurement_map.json, results/analysis_paper_extra.json,
results/analysis_linear.json (inside paper_numbers.json), results/datasets.json, results/analysis_bootstrap.json.
Output: results/text_numbers.json (each entry: value(s) and where it appears). All values are computed from the unrounded
results and rounded once, as printed (metrics in % with one decimal). A difference (percentage points) of two values printed in the paper
is the difference of the printed values (function dif).
Comparisons ("exceeds", "in n of m") use the unrounded values."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT / 'results/paper_numbers.json').read_text())
MM = json.loads((ROOT / 'results/analysis_measurement_map.json').read_text())
EX = json.loads((ROOT / 'results/analysis_paper_extra.json').read_text())
SS = json.loads((ROOT / 'results/analysis_semisynthetic.json').read_text())
T, B, E = D['tasks'], D['baselines'], D['extra']
A = ['vit', 'cnn', 'gst', 'mlp', 'linear']
NONLIN = A[:4]
V = {'obs': 0, '1/4': 1, '1/8': 2, '1k': 3}
V2 = {'obs': 0, '1/8': 2}      # the two depths of Tables S9, S13 and S14
r1 = lambda x: float(np.round(x, 1))
r2 = lambda x: float(np.round(x, 2))
dif = lambda x, y: r1(float(f'{x:.1f}') - float(f'{y:.1f}'))      # difference of two values as printed (one decimal)


def cfg(t, a, c):
    """Configuration -> stored entry. 'full' = ReAcq (ReAcq-Rand + ReAcq-Match; logistic regression: ReAcq-Match on a standard model)."""
    if c == 'full':
        c = 'm2' if a == 'linear' and 'm2' in T[t][a] else 'm12'
    return T[t][a][c]


def f1(t, a, c, v):
    return cfg(t, a, c)['f1'][V[v]]


def mean5(t, c, v, m='f1', models=A):
    xs = [cfg(t, a, c).get(m) for a in models]
    return float(np.mean([x[V[v]] for x in xs if x]))


def count(better, worse, models=A, views=V, metric='f1'):
    """Number of task x model combinations (per view) in which configuration `better` exceeds `worse`."""
    out = {}
    for v in views:
        n = w = 0
        for t in T:
            for a in models:
                x, y = cfg(t, a, better).get(metric), cfg(t, a, worse).get(metric)
                if x and y:
                    n += 1; w += x[V[v]] > y[V[v]]
        out[v] = f'{w}/{n}'
    return out


N = {}
# ---- Section 3.2, Fig. 3A: loss from observed to 1/8 with standard training (liver)
drop = {a: dif(f1('liver', a, 'plain', '1/8'), f1('liver', a, 'plain', 'obs')) for a in A}
N['fig3a_liver_standard_change_obs_to_1_8'] = dict(value=drop, where='Section 3.2, Fig. 3A')

# ---- Fig. 3B: measurement estimates and the preset shift criteria
pri = MM['_prior']
trig = {'obs': [], '1/8': []}
for tissue in ('liver', 'pbmc'):
    for g, m in MM[tissue].items():
        amax = pri[tissue]['ambient_max']
        if m['obs']['capture_sd'] > 0.5 or m['obs']['ambient'] > amax:
            trig['obs'].append(g)
        if m['8']['depth'] < 0.125 or m['8']['capture_sd'] > 0.5 or m['8']['ambient'] > amax:
            trig['1/8'].append(g)
N['fig3b_queries_triggering_preset_criteria'] = dict(value={k: f'{len(v)}/15' for k, v in trig.items()}, datasets=trig,
                                                     where='Section 3.2, Fig. 3B')
N['fig3b_capture_sd_above_prior'] = dict(value={g: r2(m['obs']['capture_sd']) for t in ('liver', 'pbmc')
                                                for g, m in MM[t].items() if m['obs']['capture_sd'] > 0.5}, where='Section 3.2 (number of queries), Fig. 3B, Table S2')
N['fig3b_ambient_percent'] = dict(value={g: r2(100 * m['obs']['ambient']) for t in ('liver', 'pbmc')
                                         for g, m in MM[t].items() if m['obs']['ambient'] > 0},
                                  criterion_percent={t: r2(100 * pri[t]['ambient_max']) for t in pri}, where='Section 3.6 (pediatric cohort), Fig. 3B, Supplementary S3, Table S2')
dep = {g: r2(m['obs']['depth']) for t in ('liver', 'pbmc') for g, m in MM[t].items() if g != 'SmartSeq2'}
N['fig3b_depth_range_molecule_data'] = dict(value=[min(dep.values()), max(dep.values())],
                                            min_dataset=min(dep, key=dep.get), where='Supplementary S3, Table S2 (library size ratio)')

# ---- Section 3.6: ReAcq-Rand
N['module1_beats_standard_nonlinear_1_8'] = dict(value=count('m1', 'plain', NONLIN, ['1/8'])['1/8'], where='Supplementary S6')

# ---- Section 3.6: ablation on the liver cohorts
AB = E['liver_ablation']
fo = {a: AB[a]['fixed_params_same_operator']['f1'] for a in NONLIN}
N['ablation_estimated_minus_range'] = dict(value={a: [dif(AB[a]['m12']['f1'][j], fo[a][j]) for j in V.values()] for a in NONLIN},
                                           n_positive=f"{sum(AB[a]['m12']['f1'][j] > fo[a][j] for a in NONLIN for j in V.values())}/16",
                                           where='Supplementary S11 (estimated parameters versus ReAcq-Rand range, four depths)')
st = {a: AB[a]['self_training']['f1'] for a in NONLIN if AB[a].get('self_training', {}).get('f1')}
N['ablation_self_training_vs_full'] = dict(value={a: dict(self_training=[r1(x) for x in st[a]], full=[r1(x) for x in AB[a]['m12']['f1']],
                                                       max_change_vs_module1=r2(max(abs(st[a][j] - AB[a]['m1']['f1'][j]) for j in V.values())),
                                                       below_full_every_view=all(x < y for x, y in zip(st[a], AB[a]['m12']['f1'])))
                                               for a in st}, where='Section 3.6')
N['liver_reacq_above_dropout'] = dict(value=f"{sum(AB[a]['m12']['f1'][j] > T['liver'][a]['drop']['f1'][j] for a in NONLIN for j in V.values())}/16",
                                      where='Supplementary S11 (four non-linear models x four depths)')
N['plain_base_module2_beats_standard_every_view'] = dict(
    value={a: all(x > y for x, y in zip(AB[a]['plain_base']['f1'], T['liver'][a]['plain']['f1'])) for a in NONLIN}
    | {'linear': all(x > y for x, y in zip(T['liver']['linear']['m2']['f1'], T['liver']['linear']['plain']['f1']))},
    where='Section 3.6')

# ---- Section 3.3: largest gain
N['task_gain_1_8'] = dict(value={t: dif(mean5(t, 'full', '1/8'), mean5(t, 'plain', '1/8')) for t in T},
                         largest=max(T, key=lambda t: mean5(t, 'full', '1/8') - mean5(t, 'plain', '1/8')),
                         where='Abstract (liver nuclei), Highlights, Section 3.3 (five-model mean, ReAcq minus standard training at one-eighth depth)')

# ---- Section 3.4, Fig. 5: lung
N['lung_1_8_standard_to_full'] = dict(value={a: [r1(f1('lung', a, 'plain', '1/8')), r1(f1('lung', a, 'full', '1/8'))] for a in A}
                                           | {'mean5': [r1(mean5('lung', 'plain', '1/8')), r1(mean5('lung', 'full', '1/8'))]},
                                           where='Section 3.4 (range over the models), Tables 3, S6 and S7')
N['lung_tools_1_8'] = dict(value={b: r1(B['lung'][b]['f1'][2]) for b in ('singler', 'celltypist', 'scnym')}, where='Section 3.4, Table S6')
gd = {a: dif(f1('lung', a, 'full', '1/8'), f1('lung', a, 'drop', '1/8')) for a in A}
N['lung_full_minus_dropout_1_8'] = dict(value=[r1(min(gd.values())), r1(max(gd.values()))], where='Section 3.4')
L = EX['donors_lung']
N['lung_donors_share_lower_range'] = dict(value={v: [r1(min(L[a]['share_lower'][j] for a in A)), r1(max(L[a]['share_lower'][j] for a in A))] for v, j in V.items() if v in ('obs', '1/8')},
                                          where='Supplementary S9 (% of the 39 donors)')
N['lung_donors_with_lower_error_1_8'] = dict(value={a: dict(n=int(L[a]['n_lower'][2]), share=r1(L[a]['share_lower'][2])) for a in A},
                                              donors=L['mlp']['n'], where='Section 3.4, Fig. 5B, Table S10')
N['lung_donor_mean_error_lower'] = dict(value={v: {a: L[a]['mean_full'][j] < L[a]['mean_standard'][j] for a in A} for v, j in V2.items()},
                                         where='Supplementary S9, Table S10')

# ---- Section 3.3, Supplementary Section S6: counts over all combinations
N['full_beats_standard'] = dict(value=count('full', 'plain'), where='Section 3.3, Fig. 4, Supplementary S6 (sum over the depths)')
N['full_beats_dropout'] = dict(value=count('full', 'drop'), where='Supplementary S6 (sum over the depths)')
for name in ('singler', 'celltypist', 'scnym'):
    per_view = {v: sum(f1(t, a, 'full', v) > B[t][name]['f1'][V[v]] for t in T for a in A) for v in V}
    N[f'full_beats_{name}'] = dict(value=f'{sum(per_view.values())}/{len(T) * len(A) * len(V)}', per_view={v: f'{w}/{len(T) * len(A)}' for v, w in per_view.items()},
                                   where='Supplementary S6')

_gm = lambda c, g, j: float(np.mean([cfg('lung', a, c)['per_group'][g][j] for a in A]))      # five-model mean printed in Table S8
lung_lg = {g: dict(loss=dif(_gm('plain', g, 0), _gm('plain', g, 2)), gain=dif(_gm('full', g, 2), _gm('plain', g, 2)))
           for g in cfg('lung', 'mlp', 'full')['per_group']}
N['lung_loss_and_gain_1_8'] = dict(value=lung_lg,
                                   where='Section 3.4, Supplementary S7 (five-model means: loss = standard training, observed minus one-eighth depth; gain = ReAcq minus standard training at one-eighth depth)')

# ---- Section 3.2, Supplementary Section S4: semi-synthetic recovery of known parameters
SV = SS['summary']
rs = [v['capture_r'][k] for v in SV.values() for k in v['capture_r']]
sl = [v['capture_slope'][k] for v in SV.values() for k in v['capture_slope']]
N['semisynthetic_recovery'] = dict(value=dict(
    capture_r=[r2(min(rs)), r2(max(rs))], capture_slope=[r2(min(sl)), r2(max(sl))],
    ambient_est_percent={a: [r1(100 * min(v['ambient_est'][a] for v in SV.values())), r1(100 * max(v['ambient_est'][a] for v in SV.values()))]
                         for a in ('0.0', '0.02', '0.05')}), where='Section 3.2, Supplementary S4, Table S3')

# ---- Supplementary Section S7: why Seibold has a low macro F1 for every method
sb = EX['seibold']
sf = [cfg('lung', a, c)['per_group']['Seibold_2020'][j] for a in A for c in ('plain', 'drop', 'm1', 'full') for j in range(4)] + \
     [B['lung'][b]['per_group']['Seibold_2020'][j] for b in ('singler', 'celltypist', 'scnym') for j in range(4)]
N['lung_seibold'] = dict(value=dict(types=sb['types'], types_below_10_cells=sb['types_below_10_cells'],
                                    largest_type_share_percent=r1(100 * sb['largest_type_share']),
                                    macro_f1_max_any_method=r1(max(sf))),
                         where='Supplementary S7')

# ---- Section 3.6, Supplementary Section S12: ReAcq-Rand base, components and self-training under real shifts (MLP, ViT)
RV = E.get('real_variants', {})


def rv(t, a, k):
    return (RV.get(t, {}).get(a, {}).get(k) or {}).get('f1')


def wins(pairs):
    n = w = 0
    for x, y in pairs:
        if x and y:
            for j in V2.values():
                n += 1; w += x[j] > y[j]
    return f'{w}/{n}'


TT = ('pbmc', 'cells', 'nuclei')
N['liver_module1_start_higher_views'] = dict(value={a: [v for v, j in V.items() if AB[a]['m12']['f1'][j] > AB[a]['plain_base']['f1'][j]]
                                                    for a in NONLIN}, where='Supplementary S11 (CNN, MLP: none)')
N['real_full_vs_self_training'] = dict(value=wins([(rv(t, a, 'm12'), rv(t, a, 'self_training')) for t in TT for a in ('mlp', 'vit')]),
                                       where='Section 3.6, Supplementary S12 (ReAcq higher than self-training)')
sd = {t: {a: [dif(rv(t, a, 'self_training')[j], rv(t, a, 'm1')[j]) for j in V2.values()] for a in ('mlp', 'vit')} for t in TT}
fl = [x for t in sd for a in sd[t] for x in sd[t][a]]
N['real_self_training_vs_module1'] = dict(value={t: {a: [r1(x) for x in sd[t][a]] for a in sd[t]} for t in sd}, lower=f"{sum(rv(t, a, 'self_training')[j] < rv(t, a, 'm1')[j] for t in TT for a in ('mlp', 'vit') for j in V2.values())}/{len(fl)}",
                                          largest_gain=r1(max(fl)),
                                          where='Section 3.6, Supplementary S12 (self-training minus the ReAcq-Rand model it starts from, macro F1; observed and one-eighth depth)')
comp = {}
for k in ('depth_only', 'depth_capture'):
    pairs = [(rv(t, a, 'm12'), rv(t, a, k)) for t in TT for a in ('mlp', 'vit')] + \
            [(AB[a]['m12']['f1'], (AB[a].get(k) or {}).get('f1')) for a in ('mlp', 'vit')]
    comp[k] = wins(pairs)
pairs = [(rv(t, a, 'depth_capture'), rv(t, a, 'depth_only')) for t in TT for a in ('mlp', 'vit')] + \
        [((AB[a].get('depth_capture') or {}).get('f1'), (AB[a].get('depth_only') or {}).get('f1')) for a in ('mlp', 'vit')]
comp['capture_over_depth_only'] = wins(pairs)
N['module2_components'] = dict(value=comp, where='Supplementary S12 (full method higher than the variant; liver, PBMC, Andrews cells and nuclei; MLP, ViT; observed and one-eighth depth)')

BT = json.loads((ROOT / 'results/analysis_bootstrap.json').read_text())
_bc = {'standard': 'plain', 'dropout': 'drop'}
_bd = lambda t, c, v: dif(mean5(t, 'full', v), mean5(t, _bc[c], v) if c in _bc else B[t][c]['f1'][V[v]])      # as printed in Table S9
N['bootstrap_ci'] = dict(value={c: dict(above_0=sum(r[c][v]['lo'] > 0 for r in BT['tasks'].values() for v in V2),
                                        largest_other_difference=max([abs(_bd(tk, c, v)) for tk, r in BT['tasks'].items() for v in V2 if r[c][v]['lo'] <= 0], default=0.0),
                                        n=len(V2) * len(BT['tasks'])) for c in ('standard', 'dropout', 'scnym', 'singler', 'celltypist')},
                         where='Section 3.3, Supplementary S8, Table S9 (task x depth intervals of ReAcq minus method entirely above 0; largest absolute difference, in percentage points, among the others)')
SY = json.loads((ROOT / 'results/scnym_check.json').read_text())
_sc = lambda q, v, c: SY['scnym'][f'{q}/{v}/{c}']['macro_f1']
_cf2, _qs = ('no_new_identity', 'new_identity_discovery'), ('Child', 'AndrewsNucleus')
N['scnym_check'] = dict(value={f'{q}/{v}': dict({c: r1(_sc(q, v, c)) for c in _cf2}, reacq_mlp=r1(SY['reference_runs'][f'{q}/{v}']['reacq_mlp']['macro_f1'])) for q in _qs for v in V2},
                        higher_configuration={f'{q}/{v}': max(_cf2, key=lambda c: _sc(q, v, c)) for q in _qs for v in V2},
                        reacq_minus_higher_configuration_min={v: r1(min(SY['reference_runs'][f'{q}/{v}']['reacq_mlp']['macro_f1'] - max(_sc(q, v, c) for c in _cf2)
                                                                        for q in _qs)) for v in V2},
                        where='Supplementary S2 (macro F1, seed 17; query/depth)')
# ---- Section 3.6: start of ReAcq-Match per model under real shifts
N['real_start_by_model'] = dict(value={a: {t: [dif(rv(t, a, 'm12')[j], rv(t, a, 'plain_base')[j]) for j in V2.values()]
                                           for t in TT if rv(t, a, 'm12') and rv(t, a, 'plain_base')} for a in ('mlp', 'vit')},
                                where='Section 3.6 (ViT, liver nuclei), Supplementary S12 (ReAcq-Rand start minus standard start, macro F1)')

bt = D['bench_time']['runs']
N['compute_module2_seconds_per_10k'] = dict(value={a: bt[a]['module2_10k']['seconds'] for a in A}, where='Highlights (under 2 min), Section 3.7, Conclusions, Table 5')
N['compute_module2_50k_over_10k'] = dict(value=[r1(min(bt[a]['module2_50k']['seconds'] / bt[a]['module2_10k']['seconds'] for a in A)),
                                                r1(max(bt[a]['module2_50k']['seconds'] / bt[a]['module2_10k']['seconds'] for a in A))],
                                         where='Section 3.7')
N['compute_reacq_rand_training_minutes_max'] = dict(value=r1(max(bt[a]['train_D']['seconds'] for a in A) / 60), where='Section 3.7')
N['compute_peak_memory_gib_max'] = dict(value=r2(max(v['gpu_gb'] for a in A for v in bt[a].values())), where='Section 3.7')

# ---- Supplementary Section S13 (linear models)
LA = D['analysis_linear']
mean = lambda k: float(np.mean([LA[s][k] for s in LA]))
N['S13_linear_analysis'] = dict(value=dict(
    spearman_change_vs_F=r2(mean('spearman_noise_vs_F')), spearman_change_vs_weight_ratio=r2(mean('spearman_noise_vs_shrink')),
    penalty_exact=[r1(mean('penalty_exact_standard')), r1(mean('penalty_exact_module1'))],
    ), where='Supplementary S13')
_lr = {t: [dif(f1(t, 'linear', 'm1', v), f1(t, 'linear', 'plain', v)) for v in V] for t in T}; _lt = ('liver', 'cells', 'nuclei')
N['S13_reacq_rand_minus_standard_linear'] = dict(value={t: [r1(x) for x in y] for t, y in _lr.items()},
    three_liver_tasks=[r1(max(max(_lr[t]) for t in _lt)), r1(min(min(_lr[t]) for t in _lt))],
    other_three_tasks=[r1(min(min(_lr[t]) for t in T if t not in _lt)), r1(max(max(_lr[t]) for t in T if t not in _lt))],
    where='Supplementary S13, Table S7 (macro F1, percentage points; every depth)')
lam = E['lambda_liver']
N['S13_lambda_sweep'] = dict(value=dict(
    linear_decreasing_every_view=all(lam['linear'][a]['f1'][j] > lam['linear'][b]['f1'][j] for j in V2.values()
                                     for a, b in zip(('0', '0.1', '0.25', '0.5', '1'), ('0.1', '0.25', '0.5', '1', '2'))),
    mlp_obs_range=[r1(min(lam['mlp'][l]['f1'][0] for l in lam['mlp'])), r1(max(lam['mlp'][l]['f1'][0] for l in lam['mlp']))],
    mlp_1_8_increasing=all(lam['mlp'][a]['f1'][2] < lam['mlp'][b]['f1'][2]
                           for a, b in zip(('0', '0.1', '0.25', '0.5', '1'), ('0.1', '0.25', '0.5', '1', '2')))), where='Supplementary S13, Table S14')

# ---- Supplementary Section S11 (components of ReAcq-Match, liver)
N['S11_no_query_above_module1_views'] = dict(value={a: [v for v, j in V.items() if AB[a]['no_query']['f1'][j] > AB[a]['m1']['f1'][j]]
                                                   for a in NONLIN}, where='Section 3.6, Supplementary S11')
_ch = [AB[a]['m12']['per_group']['Child'][j] - AB[a]['depth_capture']['per_group']['Child'][j] for a in ('vit', 'mlp') for j in V.values()]
N['pediatric_gain_from_ambient_rna'] = dict(value=[r1(min(_ch)), r1(max(_ch))],
                                            where='Section 3.6, Supplementary S11 (pediatric cohort: ReAcq minus estimated depth and gene capture; ViT and MLP, four depths)')

# ---- Table 3 (main text): macro F1 of every method, five-model means, observed and 1/8, with six-task means
MC = ('singler', 'celltypist', 'scnym', 'plain', 'drop', 'full')
def mval(t, c, v):
    return B[t][c]['f1'][V[v]] if c in ('singler', 'celltypist', 'scnym') else mean5(t, c, v)
tab2 = {v: {t: {c: r1(mval(t, c, v)) for c in MC} for t in T} for v in ('obs', '1/8')}
means6 = {v: {c: r1(np.mean([mval(t, c, v) for t in T])) for c in MC} for v in ('obs', '1/8')}
gains = {v: {t: dif(mval(t, 'full', v), mval(t, 'plain', v)) for t in T} for v in ('obs', '1/8')}
best = {v: {t: [c for c in MC if round(mval(t, c, v), 1) == max(round(mval(t, x, v), 1) for x in MC)] for t in T}
        for v in ('obs', '1/8')}
N['table3_macro_f1'] = dict(value=tab2, six_task_mean=means6, gain_over_standard=gains,
                        gain_range={v: [min(g.values()), max(g.values())] for v, g in gains.items()},
                        six_task_mean_gain={v: dif(np.mean([mval(t, 'full', v) for t in T]), np.mean([mval(t, 'plain', v) for t in T])) for v in ('obs', '1/8')},
                        best_per_task=best, where='Section 3.3, Discussion, Table 3 (macro F1, %)')

# ---- Section 3.3: methods ahead of ReAcq at observed depth
def gval(t, c, gs, v):
    f = lambda q: np.mean([q[g][V[v]] for g in gs])
    return float(f(B[t][c]['per_group']) if c in ('singler', 'celltypist', 'scnym') else np.mean([f(cfg(t, a, c)['per_group']) for a in A]))
_lead = {t: {c: dif(mval(t, c, 'obs'), mval(t, 'full', 'obs')) for c in MC if mval(t, c, 'obs') > mval(t, 'full', 'obs')} for t in T}
_nl = {a: [np.mean([T[t][a]['plain']['f1'][j] for t in T]) for j in V.values()] for a in NONLIN}
_mg = {v: [dif(T[t]['mlp']['m12']['f1'][j], T[t]['mlp']['plain']['f1'][j]) for t in T] for v, j in V.items()}
N['mlp_gain_over_standard'] = dict(value={v: [r1(min(g)), r1(max(g))] for v, g in _mg.items()}, positive=f"{sum(x > 0 for g in _mg.values() for x in g)}/24",
                                   strongest_non_linear_at_every_depth=all(max(NONLIN, key=lambda a: _nl[a][i]) == 'mlp' for i in range(len(V))),
                                   where='Section 3.3 (macro F1 of the MLP over the six tasks, smallest and largest gain per depth, printed in Fig. 4; its rank among the non-linear models under standard training)')
_sel = ('liver', 'pancreas')                     # tasks on which the settings of ReAcq-Match were selected
_g8 = {t: mval(t, 'full', '1/8') - mval(t, 'plain', '1/8') for t in T}
N['mean_gain_1_8_by_selection'] = dict(value=dict(four_tasks_not_used=r1(np.mean([g for t, g in _g8.items() if t not in _sel])), two_tasks_used=r1(np.mean([_g8[t] for t in _sel]))),
                                       where='Discussion (macro F1 at one-eighth depth, ReAcq minus standard training, percentage points)')
N['ahead_of_reacq_observed_depth'] = dict(value={t: x for t, x in _lead.items() if x}, where='Section 3.3 (macro F1, percentage points)')

# ---- Discussion: confident cells, cell types in the gene capture estimate and gain of every PBMC query at one-eighth depth
N['pbmc_confident_cells_and_gain_1_8'] = dict(value={g: dict(confident_percent=r1(100 * m['8']['confident']), cell_types=m['8']['classes_capture'], gain=dif(gval('pbmc', 'full', [g], '1/8'), gval('pbmc', 'plain', [g], '1/8'))) for g, m in MM['pbmc'].items()},
                                             where='Discussion, Tables S2 and S8')

# ---- Table 2 (main text): four metrics of every method, mean over the six tasks, with the bootstrap interval of macro F1
METRICS = {'overall_accuracy': 'acc', 'macro_precision': 'precision', 'macro_recall': 'recall', 'macro_f1': 'f1'}
def qval(t, c, v, m):
    return B[t][c][m][V[v]] if c in ('singler', 'celltypist', 'scnym') else mean5(t, c, v, m)
six_all = {v: {n: {c: float(np.mean([qval(t, c, v, m) for t in T])) for c in MC} for n, m in METRICS.items()} for v in V}
BT6 = json.loads((ROOT / 'results/analysis_bootstrap.json').read_text())['six_task_mean']['macro_f1']
_bk = {'plain': 'standard', 'drop': 'dropout', 'full': 'reacq'}
N['table2_four_metrics'] = dict(
    value={v: {n: {c: r1(x) for c, x in six_all[v][n].items()} for n in METRICS} for v in ('obs', '1/8')},
    macro_f1_interval={v: {c: [r1(BT6[_bk.get(c, c)][v]['lo']), r1(BT6[_bk.get(c, c)][v]['hi'])] for c in MC} for v in ('obs', '1/8')},
    highest={v: {n: max(x, key=x.get) for n, x in six_all[v].items()} for v in V},
    where='Table 2, Abstract, Section 3.3, Discussion (observed and one-eighth depth), Supplementary S6 (highest method at the other two depths)')
_ahead = lambda v, n: {c: r1(x - six_all[v][n]['full']) for c, x in six_all[v][n].items() if x > six_all[v][n]['full']}
_rd = json.loads((ROOT / 'results/analysis_bootstrap.json').read_text())['six_task_mean']['reacq_minus']['dropout']
N['six_task_mean_reacq_minus_dropout_interval'] = dict(value={v: [dif(six_all[v]['macro_f1']['full'], six_all[v]['macro_f1']['drop']), r1(_rd[v]['lo']), r1(_rd[v]['hi'])] for v in ('obs', '1/8')},
                                                        where='Section 3.3 (macro F1: difference, lower and upper limit)')
N['methods_above_reacq_six_task_mean'] = dict(value={v: {n: _ahead(v, n) for n in METRICS if _ahead(v, n)} for v in V},
                                              where='Abstract, Section 3.3 (none at observed and one-eighth depth), Supplementary S6 (percentage points between the highest value and ReAcq)')
N['six_task_mean_loss_obs_to_1_8'] = dict(value={c: dif(six_all['obs']['macro_f1'][c], six_all['1/8']['macro_f1'][c]) for c in ('plain', 'full')},
                                          where='Abstract, Section 3.3, Discussion (macro F1 at observed minus one-eighth depth: standard training, ReAcq)')

# ---- ablation: (a) Fig. 7 and Table S12, (b) Table 4
import importlib.util, sys as _sys
_spec = importlib.util.spec_from_file_location('paper_tables_mod', Path(__file__).resolve().parent / 'paper_tables.py')
_pt = importlib.util.module_from_spec(_spec); _argv = _sys.argv; _sys.argv = [_argv[0], str(ROOT / 'results' / '_tmp_tables')]
_spec.loader.exec_module(_pt); _sys.argv = _argv
ab_a, ab_b = _pt.ablation_values()
N['table4_ablation'] = dict(value=dict(a={n: dict(views=[r1(x) for x in v], mean=r1(np.mean(v))) for n, v in ab_a},
                                       b=[dict(row=n, liver=[r1(x) for x in lv], platform=[r1(x) for x in pv])
                                          for n, lv, pv in ab_b]),
                            where='Section 3.6; a: Fig. 7, Table S12 (last block); b: Table 4')
import shutil as _sh; _sh.rmtree(ROOT / 'results' / '_tmp_tables', ignore_errors=True)

# ---- Section 3.5 / Fig. 6: case study of the liver nuclei
NCF = EX['nuclei_confusion']
NCJ = json.loads((ROOT / 'results/analysis_nuclei_case.json').read_text())
names = NCJ['classes']
rec = {k: {names[c]: r1(NCF[k]['1/8'][i][c]) for i, c in enumerate(NCF['present'])} for k in ('standard', 'reacq')}
hep = names.index('Hepatocyte')
to_hep = {k: {names[c]: r1(NCF[k]['1/8'][i][hep]) for i, c in enumerate(NCF['present']) if c != hep} for k in ('standard', 'reacq')}
yy = np.array(NCJ['y'])
N['nuclei_case'] = dict(value=dict(recall_1_8=rec, to_hepatocyte_1_8=to_hep,
                                   cells={names[c]: n for c, n in zip(NCF['present'], NCF['cells'])},
                                   mlp_seed17_mislabeled_1_8=dict(standard=int((np.array(NCJ['pred_standard_1_8']) != yy).sum()),
                                                                   reacq=int((np.array(NCJ['pred_reacq_1_8']) != yy).sum()),
                                                                   nuclei=int(len(yy)))),
                        where='Section 3.5, Fig. 6 (recall and confusion: five-model mean, three seeds, %; mislabeled nuclei printed in Fig. 6B-C: MLP seed 17)')
CGJ = json.loads((ROOT / 'results/analysis_capture_genes.json').read_text())
gn = CGJ['genes']; rpi = [i for i, g in enumerate(gn) if g.startswith(('RPL', 'RPS')) and g not in ('RPL22L1', 'RPS27L')]
rank = lambda v: (np.argsort(np.argsort(v)) + 1)
en, ec, lnc = (np.array(CGJ[k]) for k in ('est_nuc', 'est_cell', 'lab_nuc_vs_cell'))
N['capture_genes'] = dict(value=dict(
    n_genes=CGJ['n_expressed'], pearson_nuclei=r2(CGJ['corr']['nuc']['pearson']), pearson_cells=r2(CGJ['corr']['cell']['pearson']),
    pearson_nuclei_minus_cells=r2(CGJ['corr']['nuc_minus_cell']['pearson']),
    ribosomal_genes=[gn[i] for i in rpi], ribosomal_rank_est_nuclei=sorted(int(x) for x in rank(en)[rpi]),
    ribosomal_est_nuclei=[r1(en[rpi].max()), r1(en[rpi].min())], ribosomal_est_cells=[r1(ec[rpi].max()), r1(ec[rpi].min())],
    ribosomal_label_nuclei_vs_cells=[r1(lnc[rpi].max()), r1(lnc[rpi].min())],
    ribosomal_fold_nuclei_vs_cells=[r1(float(np.exp(-lnc[rpi].max()))), r1(float(np.exp(-lnc[rpi].min())))]),
    where='Abstract and Highlights (depletion of ribosomal protein transcripts), Sections 1 and 3.5, Discussion, Fig. 6F, Supplementary S10 (log gene capture: natural log, centered on the median gene)')
N['six_task_mean_reacq_vs_dropout'] = dict(value={v: dict(reacq=r1(np.mean([mean5(t, 'full', v) for t in T])),
                                                          dropout=r1(np.mean([mean5(t, 'drop', v) for t in T])),
                                                          difference=dif(np.mean([mean5(t, 'full', v) for t in T]), np.mean([mean5(t, 'drop', v) for t in T])))
                                                    for v in V}, where='Section 3.3, Discussion (advantage over random gene dropout), Supplementary S6 (one-quarter and 1,000-count depth); macro F1, mean over the six tasks of the five-model means')
lg = {a: dif(f1('lung', a, 'full', '1/8'), f1('lung', a, 'plain', '1/8')) for a in A}
N['lung_gain_range_1_8'] = dict(value=dict(gain=[r1(min(lg.values())), r1(max(lg.values()))],
                                           reacq=[r1(min(f1('lung', a, 'full', '1/8') for a in A)), r1(max(f1('lung', a, 'full', '1/8') for a in A))]),
                                where='Section 3.4 (ReAcq minus standard training per model type at one-eighth depth; ReAcq range)')
_cf = EX['nuclei_confusion']; _nm = json.loads((ROOT / 'results/analysis_nuclei_case.json').read_text())['classes']
_rg = {_nm[c]: (_cf['standard']['1/8'][i][c], _cf['reacq']['1/8'][i][c]) for i, c in enumerate(_cf['present'])
       if _nm[c] in ('Cholangiocyte', 'Stellate', 'Macrophage', 'T')}
N['nuclei_recall_gain_range'] = dict(value=[r1(min(r - s for s, r in _rg.values())), r1(max(r - s for s, r in _rg.values()))],
                                     where='Section 3.5 (recall at one-eighth depth, five-model mean; cholangiocytes, stellate cells, macrophages, T cells)')

# ---- Abstract: every number and comparison of its Results paragraph
gain8 = {t: dif(mval(t, 'full', '1/8'), mval(t, 'plain', '1/8')) for t in T}
N['abstract'] = dict(value=dict(
    six_task_mean_macro_f1={v: {k: r1(six_all[v]['macro_f1'][c]) for k, c in (('standard', 'plain'), ('reacq', 'full'))} for v in V2},
    loss_obs_to_1_8={k: dif(six_all['obs']['macro_f1'][c], six_all['1/8']['macro_f1'][c]) for k, c in (('standard', 'plain'), ('reacq', 'full'))},
    reacq_highest_six_task_mean={v: {n: max(x, key=x.get) == 'full' for n, x in six_all[v].items()} for v in V2},
    tasks_improved_over_standard={v: f"{sum(mval(t, 'full', v) > mval(t, 'plain', v) for t in T)}/{len(T)}" for v in V2},
    largest_gain_1_8=dict(task=max(gain8, key=gain8.get), percentage_points=r1(max(gain8.values()))),
    donors_with_lower_error_1_8=[int(min(L[a]['n_lower'][2] for a in A)), int(max(L[a]['n_lower'][2] for a in A)), L['mlp']['n']]),
    where='Abstract')

(ROOT / 'results' / 'text_numbers.json').write_text(json.dumps(N, indent=1))
for k, v in N.items():
    print(k, json.dumps(v['value']), json.dumps({kk: vv for kk, vv in v.items() if kk not in ('value', 'where')}) if len(v) > 2 else '')
