r"""Writes the LaTeX tables of the paper from results/*.json only.
Main: table_data.tex (Table 1, tasks), table_metrics.tex (Table 2, four metrics of every method, mean of the six
tasks), table_main.tex (Table 3, macro F1 of every method per task), table_ablation.tex (Table 4, components of the adaptation), table_compute.tex
(Table 5, computational cost).
Supplement (Table S<n> in order of appearance): tableS_datasets (S1), tableS_estimates (S2), tableS_semisyn (S3),
tableS_liver / tableS_platforms / tableS_lung (S4-S6, four metrics), tableS_every (S7), tableS_cohort (S8),
tableS_bootstrap (S9), tableS_donors (S10), tableS_capture (S11), tableS_components (S12), tableS_realvar (S13),
tableS_linear (S14).
All values are stored unrounded in the JSON files and rounded here, once, when printed. A printed difference is the difference of the
printed values (function gain).
The five main-text tables are laid out to fit the text width of the elsarticle preprint (384 pt). They need
\usepackage{array,tabularx} and graphicx (\rotatebox, \resizebox) in the preamble, and the column types defined in
manuscript.tex: \newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}} and
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}.
Usage: python exp/paper_tables.py [out_dir]   (default verify_out/tables)"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'verify_out' / 'tables'
OUT.mkdir(parents=True, exist_ok=True)
D = json.loads((ROOT / 'results/paper_numbers.json').read_text())
EX = json.loads((ROOT / 'results/analysis_paper_extra.json').read_text())
MM = json.loads((ROOT / 'results/analysis_measurement_map.json').read_text())
DS = json.loads((ROOT / 'results/datasets.json').read_text())
SS = json.loads((ROOT / 'results/analysis_semisynthetic.json').read_text())
CG = json.loads((ROOT / 'results/analysis_capture_genes.json').read_text())
ARCH = ['vit', 'cnn', 'gst', 'mlp', 'linear']
ANAME = {'vit': 'ViT', 'cnn': 'CNN', 'gst': 'Gene-set transformer', 'mlp': 'MLP', 'linear': 'Logistic regression'}
# one name per task, identical in every table and figure (Table 1 describes the tasks)
TASKS = [('liver', 'Liver cohorts'), ('pancreas', 'Pancreas'), ('pbmc', 'PBMC'), ('cells', 'Liver whole cells'),
         ('nuclei', 'Liver nuclei'), ('lung', 'Lung')]
SHORT = dict(TASKS)
STUDY = {'Lafyatis_Rojas_2019': 'Lafyatis--Rojas 2019', 'Teichmann_Meyer_2019': 'Teichmann--Meyer 2019',
         'Barbry_Leroy_2020': 'Barbry--Leroy 2020'}
CFG = [('plain', 'Standard training'), ('drop', 'Random gene dropout'), ('m1', 'ReAcq-Rand'), ('m12', 'ReAcq')]


def get(task, a, cfg, metric):
    if cfg == 'm12' and a == 'linear' and 'm2' in D['tasks'][task]['linear']:
        cfg = 'm2'
    return D['tasks'][task][a].get(cfg, {}).get(metric)


def fmt(v, bold=False, nd=1):
    if v is None:
        return '--'
    s = f'{v:.{nd}f}'
    return f'\\textbf{{{s}}}' if bold else s


def thousands(x):
    return f'{x:,.1f}' if x != int(x) else f'{int(x):,}'


def tableS_datasets():
    """Table S1: datasets (results/datasets.json, computed from the caches by exp/paper_datasets.py)."""
    groups = [('Liver', [('MacParland', 'reference', 'MacParland'), ('Edinburgh', 'query', 'Edinburgh'),
                         ('Narmada', 'query', 'Narmada'), ('Watson', 'query, nuclei', 'Watson'),
                         ('Guilliams', 'query', 'Guilliams'), ('Thomann', 'query', 'Thomann'),
                         ('Adult, before perfusion', 'query', 'AdultT0'), ('Adult, after perfusion', 'query', 'AdultT1'),
                         ('Pediatric', 'query', 'Child'), ('Andrews whole cells', 'query', 'AndrewsCell'),
                         ('Andrews nuclei', 'query, nuclei', 'AndrewsNucleus')]),
              ('Pancreas', [('Baron', 'held out', 'Baron'), ('Segerstolpe', 'held out', 'Segerstolpe'),
                                                         ('Lawlor', 'held out', 'Lawlor')]),
              ('PBMC', [('10x Chromium', 'reference', 'Ref10x'), ('Drop-seq', 'query', 'DropSeq'), ('inDrops', 'query', 'inDrops'),
                        ('Seq-Well', 'query', 'SeqWell'), ('CEL-Seq2', 'query', 'CELSeq2'), ('Smart-seq2', 'query', 'SmartSeq2')]),
              ('Lung (HLCA core)', [(None, 'reference', None), ('Krasnow 2020', 'held out', 'Krasnow_2020'),
                                    ('Seibold 2020', 'held out', 'Seibold_2020'),
                                    ('Lafyatis--Rojas 2019', 'held out', 'Lafyatis_Rojas_2019'),
                                    ('Teichmann--Meyer 2019', 'held out', 'Teichmann_Meyer_2019'),
                                    ('Barbry--Leroy 2020', 'held out', 'Barbry_Leroy_2020')])]
    reads = {'Segerstolpe', 'Lawlor', 'SmartSeq2'}
    lung = [DS[k]['training_cells'] for _, _, k in groups[3][1] if k]
    lines = [r'\begin{table}[H]', r'\centering',
             r'\caption{Datasets.}',
             r'\label{tab:S-datasets}', r'\footnotesize', r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{llrrr}', r'\toprule',
             r'Dataset & Role & Scored cells & Donors & Median library size \\', r'\midrule']
    for gi, (gname, rows) in enumerate(groups):
        if gi:
            lines.append(r'\midrule')
        lines.append(f'\\multicolumn{{5}}{{l}}{{\\textit{{{gname}}}}} \\\\')
        for name, role, key in rows:
            if key is None:
                lines.append(f'Other ten studies & {role} & {min(lung):,}--{max(lung):,} & -- & -- \\\\')
                continue
            st = DS[key]
            cells = f"{st['cells']:,}"
            donors = f"{st['donors']}"
            lib = thousands(st['median_library']) + (' (reads)' if key in reads else '')
            lines.append(f'{name} & {role} & {cells} & {donors} & {lib} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (OUT / 'tableS_datasets.tex').write_text('\n'.join(lines) + '\n')


TOOLS = ('singler', 'celltypist', 'scnym')
PERF_ROWS = [('singler', 'SingleR'), ('celltypist', 'CellTypist'), ('scnym', 'scNym'), ('plain', 'Standard training'),
             ('drop', 'Random gene dropout'), ('m1', 'ReAcq-Rand'), ('m12', 'ReAcq')]
TRAIN_EVAL = {'liver': ('MacParland atlas', 'Eight external cohorts'),
              'pancreas': ('Two of Baron, Segerstolpe, Lawlor', 'Held-out dataset'),
              'pbmc': ('10x Chromium', 'Drop-seq, inDrops, Seq-Well, CEL-Seq2, Smart-seq2'),
              'cells': ('MacParland atlas', 'Andrews whole cells'),
              'nuclei': ('MacParland atlas', 'Andrews nuclei'),
              'lung': ('Other ten HLCA studies', 'Held-out study (five in turn)')}


def perf_table(fname, label, caption, tasks):
    """Performance table: reference, queries, method and the four metrics at observed and one-eighth depth; mean of the five model types for the four training configurations; bold = best in the task."""
    cols = COLS
    dag = set()

    def val(t, c, m, j):
        if c in TOOLS:
            return D['baselines'][t][c][m][j]
        xs = [get(t, a, c, m) for a in ARCH]
        xs = [x[j] for x in xs if x]
        if xs and len(xs) < 5:
            dag.add((t, c))
        return np.mean(xs) if xs else None

    lines = [r'\begin{table}[H]', r'\centering', r'\caption{' + caption + r'}', f'\\label{{{label}}}',
             r'\footnotesize', r'\setlength{\tabcolsep}{3.5pt}',
             r'\begin{tabular}{p{1.7cm}p{1.9cm}lcccccccc}', r'\toprule',
             r' & & & \multicolumn{2}{c}{Overall accuracy} & \multicolumn{2}{c}{Macro precision} & \multicolumn{2}{c}{Macro recall} & '
             r'\multicolumn{2}{c}{Macro F1} \\',
             r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}',
             r'Reference & Queries & Method' + r' & Obs. & 1/8' * 4 + r' \\', r'\midrule']
    for ti, t in enumerate(tasks):
        tr, ev = TRAIN_EVAL[t]
        grid = {(c, k): val(t, c, m, j) for c, _ in PERF_ROWS for k, (m, j) in enumerate(cols)}
        best = {k: max(round(grid[(c, k)], 1) for c, _ in PERF_ROWS if grid[(c, k)] is not None) for k in range(len(cols))}
        for i, (c, cname) in enumerate(PERF_ROWS):
            first = (f'\\multirow{{{len(PERF_ROWS)}}}{{1.7cm}}{{\\raggedright {tr}}} & '
                     f'\\multirow{{{len(PERF_ROWS)}}}{{1.9cm}}{{\\raggedright {ev}}}'
                     if i == 0 else ' & ')
            cells = [fmt(grid[(c, k)], grid[(c, k)] is not None and round(grid[(c, k)], 1) == best[k]) for k in range(len(cols))]
            mark = r'$^\dagger$' if (t, c) in dag else ''            # kept out of the f-string: Python < 3.12
            lines.append(f'{first} & {cname}{mark} & ' + ' & '.join(cells) + r' \\')
        if ti < len(tasks) - 1:
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}']
    if dag:
        lines.append(r'\par\smallskip\footnotesize $^\dagger$Mean of the four model types available.')
    lines.append(r'\end{table}')
    (OUT / fname).write_text('\n'.join(lines) + '\n')


def tables_perf():
    perf_table('tableS_liver.tex', 'tab:S-liver', r'Four metrics (\%) on the liver cohorts task.', ['liver'])
    perf_table('tableS_platforms.tex', 'tab:S-platforms', r'Four metrics (\%) on the pancreas, PBMC, liver whole cells and liver nuclei tasks.',
               ['pancreas', 'pbmc', 'cells', 'nuclei'])
    perf_table('tableS_lung.tex', 'tab:S-lung', r'Four metrics (\%) on the lung task.', ['lung'])


COLS = [(m, j) for m in ('acc', 'precision', 'recall', 'f1') for j in (0, 2)]            # the eight value columns of Tables S4-S6


def mean5(t, c, m, j):
    """Value of a row of Tables S4-S6: a tool, or the mean of the five model types for a training configuration."""
    if c in TOOLS:
        return D['baselines'][t][c][m][j]
    return float(np.mean([get(t, a, c, m)[j] for a in ARCH]))


def table_compute():
    bt = D['bench_time']
    ratio = max(bt['runs'][a]['train_D']['seconds'] / bt['runs'][a]['train_fixed']['seconds'] for a in ARCH)
    lines = [r'\begin{table}[!htbp]', r'\centering',
             r'\caption{Computational cost on one ' + bt['gpu'] + r' GPU.}',
             r'\label{tab:compute}', r'\small', r'\setlength{\tabcolsep}{2.5pt}', r'\begin{tabular}{lrrrrr}', r'\toprule',
             r' & \multicolumn{2}{c}{Training (s)} & \multicolumn{2}{c}{ReAcq-Match (s)} & Memory \\',
             r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
             r'Model type & Standard & ReAcq-Rand & 10,000 cells & 50,000 cells & (GiB) \\', r'\midrule']
    for a in ARCH:
        r = bt['runs'][a]
        lines.append(f"{ANAME[a]} & {r['train_fixed']['seconds']:.1f} & {r['train_D']['seconds']:.1f} & "
                     f"{r['module2_10k']['seconds']:.1f} & {r['module2_50k']['seconds']:.1f} & "
                     f"{max(v['gpu_gb'] for v in r.values()):.1f} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    lines += [r'\end{table}']
    (OUT / 'table_compute.tex').write_text('\n'.join(lines) + '\n')
    return ratio


def tableS_every():
    """Table S7: macro F1 of every model type, training configuration, task and depth (the only table with all four depths)."""
    V = ['Obs.', '1/4', '1/8', '1,000']
    lines = [r'\begin{table}[H]', r'\centering',
             r'\caption{Macro F1 (\%) for every model type, training configuration, task and depth.}\label{tab:S-every}',
             r'\scriptsize', r'\setlength{\tabcolsep}{3.2pt}', r'\begin{tabular}{@{}llcccccccccccc@{}}']
    for bi, block in enumerate((TASKS[:3], TASKS[3:])):
        lines += [r'\midrule' if bi else r'\toprule', ' & & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{{n}}}' for _, n in block) + r' \\',
                  r'\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}',
                  r'Model type & Configuration & ' + ' & '.join(V * 3) + r' \\', r'\midrule']
        for a in ARCH:
            for i, (c, cname) in enumerate(CFG + ([('m12x', 'ReAcq-Rand + ReAcq-Match')] if a == 'linear' else [])):
                row = [D['tasks'][t][a]['m12']['f1'] if c == 'm12x' else get(t, a, c, 'f1') for t, _ in block]
                lines.append(f"{ANAME[a] if i == 0 else ''} & {cname} & " + ' & '.join(fmt(x) for v in row for x in v) + r' \\')
            lines.append(r'\addlinespace[2pt]')
        for b, bname in (('singler', 'SingleR'), ('celltypist', 'CellTypist'), ('scnym', 'scNym')):
            lines.append(f'{bname} & & ' + ' & '.join(fmt(x) for t, _ in block for x in D['baselines'][t][b]['f1']) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (OUT / 'tableS_every.tex').write_text('\n'.join(lines) + '\n')


# one row name per configuration, the same as in Table 4, Fig. 7 and Table S13
S2_ROWS = [('plain', 'Standard training (no adaptation)'),
           ('m1', 'ReAcq-Rand (no adaptation)'),
           ('plain_base', 'Standard training + ReAcq-Match'),
           ('fixed_params_same_operator', 'ReAcq-Rand + adaptation, ReAcq-Rand range'),
           ('no_query', 'No query term (300 steps)'),
           ('self_training', 'Self-training, no re-acquisition'),
           ('depth_only', 'Estimated depth only'),
           ('depth_capture', 'Estimated depth and gene capture'),
           ('m12', 'ReAcq (ReAcq-Rand + ReAcq-Match)'),
           ('drop', 'Random gene dropout')]


def tableS_components():
    """Table S12: every variant per model type; the last block gives the mean of the four non-linear models per depth and over
    the four depths, for the configurations that were run for all four."""
    A = D['extra']['liver_ablation']
    V = ['Obs.', '1/4', '1/8', '1,000']

    def cell(k, a):
        r = D['tasks']['liver'][a][k] if k in ('plain', 'drop') else A.get(a, {}).get(k)
        return r.get('f1') if r else None

    lines = [r'\begin{table}[H]', r'\centering',
             r'\caption{Components of ReAcq-Match on the liver cohorts (macro F1, \%).}',
             r'\label{tab:S-components}', r'\small',
             r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{>{\raggedright\arraybackslash}p{6.4cm}cccccccc}', r'\toprule']
    for bi, pair in enumerate((('vit', 'cnn'), ('gst', 'mlp'))):
        if bi:
            lines.append(r'\midrule')
        lines.append(' & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{{ANAME[a]}}}' for a in pair) + r' \\')
        lines.append(r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}')
        lines.append('Variant & ' + ' & '.join(V + V) + r' \\')
        lines.append(r'\midrule')
        for i, (k, nm) in enumerate(S2_ROWS):
            vals = []
            for a in pair:
                f = cell(k, a)
                vals += [fmt(x) for x in f] if f else ['--'] * 4
            lines.append(f'{i + 1}. {nm} & ' + ' & '.join(vals) + r' \\')
    lines += [r'\midrule', r' & \multicolumn{5}{c}{Mean of the four non-linear models} & & & \\', r'\cmidrule(lr){2-6}',
              'Variant & ' + ' & '.join(V) + r' & Mean & & & \\', r'\midrule']
    for i, (k, nm) in enumerate(S2_ROWS):
        f = [cell(k, a) for a in NONLIN]
        if all(f):
            m = np.mean(f, 0)
            lines.append(f'{i + 1}. {nm} & ' + ' & '.join(fmt(x) for x in (*m, np.mean(m))) + r' & & & \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (OUT / 'tableS_components.tex').write_text('\n'.join(lines) + '\n')


def tableS_donors():
    L = EX['donors_lung']
    lines = [r'\begin{table}[H]', r'\centering',
             r'\caption{Cell type proportion error per donor in the lung.}',
             r'\label{tab:S-donors}', r'\small', r'\begin{tabular}{lcccccc}', r'\toprule',
             r' & \multicolumn{2}{c}{Standard training (\%)} & \multicolumn{2}{c}{ReAcq (\%)} & \multicolumn{2}{c}{Donors with lower error (\%)} \\',
             r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
             r'Model type' + r' & Obs. & 1/8' * 3 + r' \\', r'\midrule']
    for a in ARCH:
        r = L[a]
        lines.append(f"{ANAME[a]} & " + ' & '.join(f'{r[k][j]:.{n}f}' for k, n in (('mean_standard', 1), ('mean_full', 1), ('share_lower', 0))
                                                    for j in (0, 2)) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (OUT / 'tableS_donors.tex').write_text('\n'.join(lines) + '\n')


def tableS_estimates():
    nice = {'AdultT0': 'Adult, before perfusion', 'AdultT1': 'Adult, after perfusion', 'Child': 'Pediatric',
            'AndrewsCell': 'Andrews whole cells', 'AndrewsNucleus': 'Andrews nuclei', 'DropSeq': 'Drop-seq',
            'SeqWell': 'Seq-Well', 'CELSeq2': 'CEL-Seq2', 'SmartSeq2': 'Smart-seq2 (reads)'}
    lines = [r'\begin{table}[H]', r'\centering',
             r'\caption{Measurement parameters of each query estimated by ReAcq-Match.}',
             r'\label{tab:S-estimates}', r'\small',
             r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{lcccccccccc}', r'\toprule',
             r' & \multicolumn{2}{c}{\begin{tabular}[b]{@{}c@{}}Library\\size ratio\end{tabular}} & '
             r'\multicolumn{2}{c}{\begin{tabular}[b]{@{}c@{}}Gene capture\\SD\end{tabular}} & '
             r'\multicolumn{2}{c}{\begin{tabular}[b]{@{}c@{}}Excess ambient\\RNA level (\%)\end{tabular}} & '
             r'\multicolumn{2}{c}{\begin{tabular}[b]{@{}c@{}}Confident\\(\%)\end{tabular}} & '
             r'\multicolumn{2}{c}{\begin{tabular}[b]{@{}c@{}}Cell\\types\end{tabular}} \\',
             r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}',
             r'Query & Obs. & 1/8 & Obs. & 1/8 & Obs. & 1/8 & Obs. & 1/8 & Obs. & 1/8 \\', r'\midrule']
    for t in ('liver', 'pbmc'):
        if t == 'pbmc':
            lines.append(r'\midrule')
        for g, v in MM[t].items():
            o, e = v['obs'], v['8']
            cl = lambda x: f"{x['classes_capture']}/{x['classes_ambient']}"
            lines.append(f"{nice.get(g, g)} & {o['depth']:.2f} & {e['depth']:.3f} & {o['capture_sd']:.2f} & "
                         f"{e['capture_sd']:.2f} & {100 * o['ambient']:.2f} & {100 * e['ambient']:.2f} & "
                         f"{100 * o['confident']:.0f} & {100 * e['confident']:.0f} & {cl(o)} & {cl(e)} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (OUT / 'tableS_estimates.tex').write_text('\n'.join(lines) + '\n')


def tableS_cohort():
    """Per cohort / study: mean of the five models for standard training and ReAcq, and the two existing tools."""
    nice = {'AdultT0': 'Adult, before perfusion', 'AdultT1': 'Adult, after perfusion', 'Child': 'Pediatric',
            'AndrewsCell': 'Andrews whole cells', 'AndrewsNucleus': 'Andrews nuclei', 'DropSeq': 'Drop-seq',
            'SeqWell': 'Seq-Well', 'CELSeq2': 'CEL-Seq2', 'SmartSeq2': 'Smart-seq2', **STUDY}
    lines = [r'{\footnotesize\setlength{\tabcolsep}{2pt}', r'\begin{longtable}{lcccccccccc}',
             r'\caption{Macro F1 (\%) for every query. Std.: standard training.}\label{tab:S-cohort}\\',
             r'\toprule',
             r' & \multicolumn{5}{c}{Observed depth} & \multicolumn{5}{c}{One-eighth depth} \\',
             r'\cmidrule(lr){2-6}\cmidrule(lr){7-11}',
             r'Query & Std. & ReAcq & SingleR & CellTypist & scNym & Std. & ReAcq & SingleR & CellTypist & scNym \\', r'\midrule',
             r'\endfirsthead', r'\toprule',
             r' & \multicolumn{5}{c}{Observed depth} & \multicolumn{5}{c}{One-eighth depth} \\',
             r'\cmidrule(lr){2-6}\cmidrule(lr){7-11}',
             r'Query & Std. & ReAcq & SingleR & CellTypist & scNym & Std. & ReAcq & SingleR & CellTypist & scNym \\', r'\midrule',
             r'\endhead']
    for t, tname in TASKS:
        if t == 'nuclei':
            continue
        lines.append(f'\\multicolumn{{11}}{{l}}{{\\textit{{{tname if t != "cells" else "Liver whole cells and liver nuclei"}}}}} \\\\*')
        groups = list(D['tasks'][t]['mlp']['m12'].get('per_group', {}).keys())
        if t == 'cells':
            groups = ['AndrewsCell', 'AndrewsNucleus']
        for g in groups:
            tt = 'nuclei' if g == 'AndrewsNucleus' else t
            def pg(task, a, cfg):
                c = 'm2' if (cfg == 'm12' and a == 'linear' and 'm2' in D['tasks'][task]['linear']) else cfg
                r = D['tasks'][task][a][c].get('per_group', {})
                return r.get(g) or (D['tasks'][task][a][c].get('f1') if task in ('cells', 'nuclei') else None)
            vals = []
            for j in (0, 2):
                st = [pg(tt, a, 'plain') for a in ARCH]; fu = [pg(tt, a, 'm12') for a in ARCH]
                tl = [D['baselines'][tt][b].get('per_group', {}).get(g) or D['baselines'][tt][b]['f1'] for b in TOOLS]
                vals += [np.mean([x[j] for x in st]), np.mean([x[j] for x in fu])] + [x[j] for x in tl]
            name = nice.get(g, g.replace('_', ' '))
            lines.append(name + ' & ' + ' & '.join(fmt(v) for v in vals) + r' \\')
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines += [r'\end{longtable}', r'}']
    (OUT / 'tableS_cohort.tex').write_text('\n'.join(lines) + '\n')


def tableS_linear():
    """Why ReAcq-Rand costs a linear model accuracy: consistency weight sweep (liver cohorts, macro F1)."""
    E = D['extra']['lambda_liver']
    lines = [r'\begin{table}[H]', r'\centering',
             r'\caption{Consistency weight $\lambda$ on the liver cohorts (macro F1, \%).}',
             r'\label{tab:S-linear}', r'\small', r'\begin{tabular}{lcccc}', r'\toprule',
             r' & \multicolumn{2}{c}{Logistic regression} & \multicolumn{2}{c}{MLP} \\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
             r'$\lambda$ & Obs. & 1/8 & Obs. & 1/8 \\', r'\midrule']
    for l in ('0', '0.1', '0.25', '0.5', '1', '2'):
        lines.append(f'{l} & ' + ' & '.join(fmt(E[a][l]['f1'][j]) for a in ('linear', 'mlp') for j in (0, 2)) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (OUT / 'tableS_linear.tex').write_text('\n'.join(lines) + '\n')


def tableS_semisyn():
    """Semi-synthetic check of the estimation step (Supplementary Section S4)."""
    S = SS['summary']
    lines = [r'\begin{table}[H]', r'\centering',
             r'\caption{Recovery of known measurement parameters by the estimation step of ReAcq-Match.}',
             r'\label{tab:S-semisyn}', r'\small',
             r'\begin{tabular}{lcccccccc}', r'\toprule',
             r' & \multicolumn{2}{c}{Log gene capture, $r$} & \multicolumn{2}{c}{Log gene capture, slope} & \multicolumn{3}{c}{Excess ambient RNA level (\%)} \\',
             r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}',
             r'Relative depth $p$ & SD 0.5 & SD 1 & SD 0.5 & SD 1 & true 0\% & true 2\% & true 5\% \\', r'\midrule']
    for k, name in (('1.0', '1'), ('0.5', '1/2'), ('0.25', '1/4')):
        v = S[k]
        lines.append(f"{name} & {v['capture_r']['0.5']:.2f} & {v['capture_r']['1.0']:.2f} & {v['capture_slope']['0.5']:.2f} & "
                     f"{v['capture_slope']['1.0']:.2f} & {100 * v['ambient_est']['0.0']:.1f} & {100 * v['ambient_est']['0.02']:.1f} & "
                     f"{100 * v['ambient_est']['0.05']:.1f} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (OUT / 'tableS_semisyn.tex').write_text('\n'.join(lines) + '\n')


def tableS_realvar():
    """ReAcq-Match variants on the PBMC and Andrews tasks, MLP and ViT (Supplementary Section S12)."""
    R = D['extra']['real_variants']
    rows = [('standard', 'Standard training'), ('m1', 'ReAcq-Rand'), ('plain_base', 'Standard training + ReAcq-Match'),
            ('depth_only', 'Estimated depth only'), ('depth_capture', 'Estimated depth and gene capture'),
            ('self_training', 'Self-training, no re-acquisition'), ('m12', 'ReAcq (ReAcq-Rand + ReAcq-Match)')]
    tasks = [('pbmc', 'PBMC'), ('cells', 'Liver whole cells'), ('nuclei', 'Liver nuclei')]
    lines = [r'\begin{table}[H]', r'\centering',
             r'\caption{ReAcq-Match variants on the PBMC and Andrews tasks (macro F1, \%).}',
             r'\label{tab:S-realvar}', r'\small', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{llcccccc}', r'\toprule',
             r' & & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{n}}}' for _, n in tasks) + r' \\',
             r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}',
             r'Model type & Variant & ' + ' & '.join(['Obs. & 1/8'] * 3) + r' \\', r'\midrule']
    for ai, a in enumerate(('mlp', 'vit')):
        if ai:
            lines.append(r'\midrule')
        for i, (k, nm) in enumerate(rows):
            cells = []
            for t, _ in tasks:
                f = R[t][a][k].get('f1')
                cells += [fmt(f[0]), fmt(f[2])] if f else ['--', '--']
            lines.append(f"{ANAME[a] if i == 0 else ''} & {nm} & " + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (OUT / 'tableS_realvar.tex').write_text('\n'.join(lines) + '\n')


def tableS_bootstrap():
    """Bootstrap intervals of the main comparisons (Supplementary Section S8; results/analysis_bootstrap.json)."""
    BT = json.loads((ROOT / 'results/analysis_bootstrap.json').read_text())
    comps = [('standard', 'Standard training'), ('dropout', 'Random gene dropout'), ('scnym', 'scNym'),
             ('singler', 'SingleR'), ('celltypist', 'CellTypist')]
    V = [('obs', 'Observed depth'), ('1/8', 'One-eighth depth')]
    key, view = {'standard': 'plain', 'dropout': 'drop'}, {'obs': 0, '1/8': 2}

    def cell(t, c, v):                                           # difference of the values printed in Table 3, with the interval
        x = BT['tasks'][t][c][v]; a, b = mean5(t, 'm12', 'f1', view[v]), mean5(t, key.get(c, c), 'f1', view[v])
        assert abs(a - b - x['diff']) < 1e-6                     # both files hold the same difference
        return f"{gain(a, b)} [{x['lo']:.1f}, {x['hi']:.1f}]".replace('-', '$-$')
    lines = [r'\begin{table}[H]', r'\centering',
             r'\caption{Difference in macro F1 (percentage points) between ReAcq and each comparison method, with 95\% bootstrap intervals.}',
             r'\label{tab:S-bootstrap}', r'\footnotesize',
             r'\begin{tabular}{llcc}', r'\toprule',
             r'Task & Comparison method & ' + ' & '.join(n for _, n in V) + r' \\', r'\midrule']
    for ti, (t, _) in enumerate(TASKS):
        if ti:
            lines.append(r'\midrule')
        for i, (c, cn) in enumerate(comps):
            lines.append(f"{SHORT[t] if i == 0 else ''} & {cn} & " + ' & '.join(cell(t, c, v) for v, _ in V) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (OUT / 'tableS_bootstrap.tex').write_text('\n'.join(lines) + '\n')


# ---------------------------------------------------------------------------------------------------- main-text tables
# Table 1: the tasks grouped by the measurement shift they test, one row per task (name, reference, queries)
TASK_SHIFTS = [('Cohort shift', ['liver', 'cells', 'lung']), ('Technology shift', ['pancreas', 'pbmc']),
               ('Cohort and cell-versus-nucleus shift', ['nuclei'])]
TASK_ROWS = {'liver': ('Liver cohorts', 'MacParland atlas', 'Eight external cohorts'),
             'cells': ('Liver whole cells', 'MacParland atlas', 'Andrews whole cells'),
             'lung': ('Lung', 'Other ten studies', 'Each of five studies'),
             'pancreas': ('Pancreas', 'Other two datasets', 'Each of three datasets'),
             'pbmc': ('PBMC', '10x Chromium', 'Five other technologies'),
             'nuclei': ('Liver nuclei', 'MacParland atlas', 'Andrews nuclei')}
TASK_GROUPS = {'liver': ['Edinburgh', 'Narmada', 'Watson', 'Guilliams', 'Thomann', 'AdultT0', 'AdultT1', 'Child'],
               'pancreas': ['Baron', 'Segerstolpe', 'Lawlor'], 'pbmc': ['DropSeq', 'inDrops', 'SeqWell', 'CELSeq2', 'SmartSeq2'],
               'cells': ['AndrewsCell'], 'nuclei': ['AndrewsNucleus'],
               'lung': ['Krasnow_2020', 'Seibold_2020', 'Lafyatis_Rojas_2019', 'Teichmann_Meyer_2019', 'Barbry_Leroy_2020']}


def table_data():
    """Table 1 (main text): the six tasks, the shift each tests, reference, queries and cell numbers."""
    train = {'liver': f"{DS['MacParland']['cells']:,}", 'cells': f"{DS['MacParland']['cells']:,}",
             'nuclei': f"{DS['MacParland']['cells']:,}", 'pbmc': f"{DS['Ref10x']['cells']:,}"}
    pa = [sum(DS[h]['all_cells'] for h in TASK_GROUPS['pancreas'] if h != g) for g in TASK_GROUPS['pancreas']]
    lu = [DS[g]['training_cells'] for g in TASK_GROUPS['lung']]
    train['pancreas'] = f'{min(pa):,}--{max(pa):,}'
    train['lung'] = f'{min(lu):,}--{max(lu):,}'
    lines = [r'\begin{table}[!htb]', r'\centering',
             r'\caption{The six annotation tasks. Scored cells: query cells whose cell type is present in the reference. '
             r'Ranges: the reference depends on the held-out data.}',
             r'\label{tab:data}', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}',
             r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllrr@{}}', r'\toprule',
             r'Task & Reference & Queries & '
             r'\begin{tabular}[b]{@{}r@{}}Reference\\cells\end{tabular} & \begin{tabular}[b]{@{}r@{}}Scored\\cells\end{tabular} \\']
    for shift, tasks in TASK_SHIFTS:
        lines += [r'\midrule', rf'\multicolumn{{5}}{{@{{}}l}}{{\textit{{{shift}}}}} \\']
        for t in tasks:
            name, tr, ev = TASK_ROWS[t]
            scored = sum(DS[g]['cells'] for g in TASK_GROUPS[t])
            lines.append(f'{name} & {tr} & {ev} & {train[t]} & {scored:,} \\\\')
    lines += [r'\bottomrule', r'\end{tabular*}']
    lines += [r'\end{table}']
    (OUT / 'table_data.tex').write_text('\n'.join(lines) + '\n')


MAIN_COLS = [('singler', 'SingleR'), ('celltypist', 'CellTypist'), ('scnym', 'scNym'), ('plain', 'Standard training'),
             ('drop', 'Random gene dropout'), ('m12', 'ReAcq')]
MAIN_TASKS = TASKS
# column headers of Table 3 set on two lines to keep the table narrow (other columns use their name from MAIN_COLS)
MAIN_HEAD = {'drop': r'\begin{tabular}[b]{@{}c@{}}Random gene\\dropout\end{tabular}',
             'plain': r'\begin{tabular}[b]{@{}c@{}}Standard\\training\end{tabular}'}


def gain(x, y):
    """Difference of two values as printed (one decimal), with its sign."""
    return f"{float(f'{x:.1f}') - float(f'{y:.1f}'):+.1f}"


def rank_marks(vals):
    """bold for the highest, underline for the second highest value of a row (compared as printed, one decimal)."""
    r = {c: round(v, 1) for c, v in vals.items()}
    top = sorted(set(r.values()), reverse=True)
    out = {}
    for c, v in vals.items():
        s = f'{v:.1f}'
        out[c] = f'\\textbf{{{s}}}' if r[c] == top[0] else (f'\\underline{{{s}}}' if len(top) > 1 and r[c] == top[1] else s)
    return out


def table_metrics():
    """Table 2 (main text): overall accuracy, macro precision, macro recall and macro F1 of every method, mean over the six tasks, at
    observed and one-eighth depth, with the 95% bootstrap interval of macro F1 (results/analysis_bootstrap.json)."""
    BT = json.loads((ROOT / 'results/analysis_bootstrap.json').read_text())['six_task_mean']['macro_f1']
    key = {'plain': 'standard', 'drop': 'dropout', 'm12': 'reacq'}
    lines = [r'\begin{table}[!htbp]', r'\centering',
             r'\caption{Four metrics (\%), mean over the six tasks (bold: highest, underlined: second highest). $\Delta$: gain of ReAcq over standard training.}',
             r'\label{tab:metrics}', r'\footnotesize', r'\setlength{\tabcolsep}{6pt}',
             r'\begin{tabular}{@{}lcccc@{}}', r'\toprule',
             r'Method & ' + ' & '.join(r'\begin{tabular}[b]{@{}c@{}}' + h + r'\end{tabular}' for h in
                                      (r'Overall\\accuracy', r'Macro\\precision', r'Macro\\recall', r'Macro F1\\{}[95\% interval]')) + r' \\',
             r'\midrule']
    for j, view, block in ((0, 'obs', 'Observed depth'), (2, '1/8', 'One-eighth depth')):
        if j:
            lines.append(r'\midrule')
        lines.append(f'\\multicolumn{{5}}{{l}}{{\\textit{{{block}}}}} \\\\')
        v = {m: {c: float(np.mean([mean5(t, c, m, j) for t, _ in TASKS])) for c, _ in MAIN_COLS} for m in ('acc', 'precision', 'recall', 'f1')}
        s = {m: rank_marks(x) for m, x in v.items()}
        for c, name in MAIN_COLS:
            b = BT[key.get(c, c)][view]
            assert abs(b['value'] - v['f1'][c]) < 1e-6          # both files hold the same means
            lines.append(f"{name} & " + ' & '.join(s[m][c] for m in v) + f" [{b['lo']:.1f}, {b['hi']:.1f}]" + r' \\')
        lines += [r'\cmidrule(lr){1-5}', r'$\Delta$ & ' + ' & '.join(gain(x['m12'], x['plain']) for x in v.values()) + r' \\']
    lines += [r'\bottomrule', r'\end{tabular}']
    lines += [r'\end{table}']
    (OUT / 'table_metrics.tex').write_text('\n'.join(lines) + '\n')


def table_main():
    """Table 3 (main text): macro F1 of every method for the six tasks at observed and one-eighth depth, with the
    mean over the tasks and the gain of ReAcq over standard training (Delta)."""
    lines = [r'\begin{table}[!htbp]', r'\centering',
             r'\caption{Macro F1 (\%) on the six tasks (bold: highest, underlined: second highest). $\Delta$: gain of ReAcq over standard training.}',
             r'\label{tab:main}', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}',
             r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{@{}lccccccc@{}}', r'\toprule',
             r'Task & ' + ' & '.join(MAIN_HEAD.get(c, n) for c, n in MAIN_COLS) + r' & $\Delta$ \\', r'\midrule']
    for j, block in ((0, 'Observed depth'), (2, 'One-eighth depth')):
        if j:
            lines.append(r'\midrule')
        lines.append(f'\\multicolumn{{8}}{{l}}{{\\textit{{{block}}}}} \\\\')
        allv = {c: [] for c, _ in MAIN_COLS}
        for t, tname in MAIN_TASKS:
            v = {c: mean5(t, c, 'f1', j) for c, _ in MAIN_COLS}
            for c in v:
                allv[c].append(v[c])
            m = rank_marks(v)
            lines.append(tname + ' & ' + ' & '.join(m[c] for c, _ in MAIN_COLS) + f" & {gain(v['m12'], v['plain'])}" + r' \\')
        mv = {c: float(np.mean(x)) for c, x in allv.items()}
        m = rank_marks(mv)
        lines += [r'\cmidrule(lr){1-8}', 'Mean of six tasks & ' + ' & '.join(m[c] for c, _ in MAIN_COLS) +
                  f" & {gain(mv['m12'], mv['plain'])}" + r' \\']
    lines += [r'\bottomrule', r'\end{tabular}}']
    lines += [r'\end{table}']
    (OUT / 'table_main.tex').write_text('\n'.join(lines) + '\n')


NONLIN = ['vit', 'cnn', 'gst', 'mlp']


def ablation_values():
    """Unrounded values of (a) the ablation on the liver cohorts, mean of the four non-linear models over cohorts and seeds, four
    depths (Fig. 7 and last block of Table S12), and (b) Table 4: adaptation components started from the ReAcq-Rand model, mean of the ViT and the MLP, liver and PBMC/Andrews
    (PBMC, Andrews whole cells and nuclei: mean of the three task means)."""
    AB, R = D['extra']['liver_ablation'], D['extra']['real_variants']
    m4 = lambda f: np.mean([f(a) for a in NONLIN], 0).tolist()
    a = [('Standard training', m4(lambda x: get('liver', x, 'plain', 'f1'))),
         ('ReAcq-Rand', m4(lambda x: get('liver', x, 'm1', 'f1'))),
         ('ReAcq-Rand + adaptation, ReAcq-Rand range', m4(lambda x: AB[x]['fixed_params_same_operator']['f1'])),
         ('ReAcq (ReAcq-Rand + ReAcq-Match)', m4(lambda x: AB[x]['m12']['f1'])),
         ('Standard training + ReAcq-Match', m4(lambda x: AB[x]['plain_base']['f1'])),
         ('Random gene dropout', m4(lambda x: get('liver', x, 'drop', 'f1')))]
    for x in NONLIN:                        # the ablation run of ReAcq is the run of the main tables
        assert AB[x]['m12']['f1'] == D['tasks']['liver'][x]['m12']['f1'] and AB[x]['m1']['f1'] == D['tasks']['liver'][x]['m1']['f1']
    VM = ('vit', 'mlp')
    lv = lambda k: np.mean([AB[x][k]['f1'] for x in VM], 0)
    pl = lambda k: np.mean([np.mean([R[t][x][k]['f1'] for x in VM], 0) for t in ('pbmc', 'cells', 'nuclei')], 0)
    # row names as in Tables S12 and S13 (one name per configuration)
    b = [('ReAcq-Rand (no adaptation)', lv('m1'), pl('m1')),
         ('Self-training, no re-acquisition', lv('self_training'), pl('self_training')),
         ('Estimated depth only', lv('depth_only'), pl('depth_only')),
         ('Estimated depth and gene capture', lv('depth_capture'), pl('depth_capture')),
         ('ReAcq (ReAcq-Rand + ReAcq-Match)', lv('m12'), pl('m12'))]
    b = [(n, [float(x[0]), float(x[2])], [float(y[0]), float(y[2])]) for n, x, y in b]
    return a, b


def table_ablation():
    """Table 4 (main text): components of the adaptation, started from the ReAcq-Rand model (macro F1)."""
    _, b = ablation_values()
    bb = [max(round(r[1][j], 1) for r in b) for j in range(2)] + [max(round(r[2][j], 1) for r in b) for j in range(2)]
    lines = [r'\begin{table}[!htbp]', r'\centering',
             r'\caption{Ablation of the adaptation (macro F1, \%, mean of the ViT and the MLP; bold: highest). Andrews: liver whole cells and liver nuclei tasks.}',
             r'\label{tab:ablation}', r'\footnotesize', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabularx}{\textwidth}{@{}Yrrrr@{}}', r'\toprule',
             r' & \multicolumn{2}{c}{Liver cohorts} & \multicolumn{2}{c}{PBMC and Andrews} \\',
             r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
             r'Configuration & Observed & 1/8 & Observed & 1/8 \\', r'\midrule']
    for i, (n, lv, pv) in enumerate(b):
        vals = [fmt(lv[j], round(lv[j], 1) == bb[j]) for j in range(2)] + \
               [fmt(pv[j], round(pv[j], 1) == bb[2 + j]) for j in range(2)]
        lines.append(f'{n} & ' + ' & '.join(vals) + r' \\')
        if i == 0:
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabularx}', r'\end{table}']
    (OUT / 'table_ablation.tex').write_text('\n'.join(lines) + '\n')


def tableS_capture():
    """Table S11: the ten genes with the lowest gene capture estimated by ReAcq-Match for the Andrews nuclei
    (results/analysis_capture_genes.json)."""
    lines = [r'\begin{table}[H]', r'\centering',
             r'\caption{Genes with the lowest estimated gene capture in the Andrews nuclei (log gene capture).}',
             r'\label{tab:S-capture}', r'\small', r'\begin{tabular}{lrrrl}', r'\toprule',
             r'Gene & Estimated & True labels & Nuclei/cells & Expressed in \\', r'\midrule']
    num = lambda v: f"{v:.2f}".replace('-', '$-$')          # minus signs only in the numbers; gene names keep their hyphen
    for r in CG['lowest_nuc']:
        lines.append(f"{r['gene']} & {num(r['est_nuc'])} & {num(r['lab_nuc'])} & {num(r['lab_nuc_vs_cell'])} & {r['top_ref_class']}" + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (OUT / 'tableS_capture.tex').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    table_data(); table_metrics(); table_main(); table_ablation(); table_compute()
    tableS_datasets(); tables_perf(); tableS_every(); tableS_components(); tableS_estimates(); tableS_cohort(); tableS_donors()
    tableS_linear(); tableS_semisyn(); tableS_realvar(); tableS_bootstrap(); tableS_capture()
    print('wrote tables to', OUT)
