"""Draws the data figures of the paper (Figs. 3-7) from results/*.json only (no recomputation).
Fig. 3: lower depth and measurement parameters of the real queries; Fig. 4: gain of ReAcq per task and model type (heatmap); Fig. 5: held-out lung studies; Fig. 6: case study of the liver nuclei;
Fig. 7: ablation on the liver cohorts per depth.
Output: <out>/fig{3..7}.pdf (vector, fonts embedded), .png previews; <out>/figure_facts.json.
Usage: python exp/paper_figures.py [out_dir]   (default verify_out/figures; matplotlib 3.10 or later)
Inputs: results/paper_numbers.json (exp/paper_data.py), results/analysis_measurement_map.json,
results/analysis_paper_extra.json (exp/analysis_paper_extra.py),
results/analysis_nuclei_case.json (exp/analysis_nuclei_case.py) and results/analysis_capture_genes.json
(exp/analysis_capture_genes.py); the last two need the expression data and are shipped as inputs."""
import json, logging, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'verify_out' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
D = json.loads((ROOT / 'results/paper_numbers.json').read_text())
MM = json.loads((ROOT / 'results/analysis_measurement_map.json').read_text())
EX = json.loads((ROOT / 'results/analysis_paper_extra.json').read_text())
NC = json.loads((ROOT / 'results/analysis_nuclei_case.json').read_text())
CG = json.loads((ROOT / 'results/analysis_capture_genes.json').read_text())

logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)      # silent fallback when Arial is not installed
plt.rcParams.update({
    'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9.5,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9, 'axes.linewidth': 0.8, 'axes.edgecolor': '#333333',
    'axes.grid': True, 'grid.color': '#d9d9d9', 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'mathtext.fontset': 'stix',
    'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 600, 'lines.linewidth': 1.6, 'lines.markersize': 6,
})
MW = 190 / 25.4                                                     # Elsevier full width (in)
ARCH = ['vit', 'cnn', 'gst', 'mlp', 'linear']
ANAME = {'vit': 'ViT', 'cnn': 'CNN', 'gst': 'Gene-set transformer', 'mlp': 'MLP', 'linear': 'Logistic regression'}
AWRAP = {**ANAME, 'gst': 'Gene-set\ntransformer', 'linear': 'Logistic\nregression'}
# one color and marker per method and per model type, identical in every figure
TOOLS = ('singler', 'celltypist', 'scnym')
STY = {'singler': ('SingleR', '#8c9a2b', '^'), 'celltypist': ('CellTypist', '#f2b134', 'v'), 'scnym': ('scNym', '#2a9d8f', 'h'),
       'plain': ('Standard training', '#2b5fa8', 's'), 'drop': ('Random gene dropout', '#b79ad6', 'X'),
       'm1': ('ReAcq-Rand', '#4d8b31', 'D'), 'fixed': ('ReAcq-Rand + adaptation,\nReAcq-Rand range', '#8c564b', 'v'),
       'm12': ('ReAcq', '#d62839', 'o')}
MCOL = {'vit': '#2f6fb7', 'cnn': '#f28e2b', 'gst': '#3a9d5d', 'mlp': '#b48ad8', 'linear': '#7a4a35'}
MMARK = {'vit': 'o', 'cnn': 's', 'gst': 'D', 'mlp': '^', 'linear': 'v'}
METHODS = ['singler', 'celltypist', 'scnym', 'plain', 'drop', 'm12']
TASKS6 = [('liver', 'Liver cohorts'), ('pancreas', 'Pancreas'), ('pbmc', 'PBMC'), ('cells', 'Liver whole cells'),
          ('nuclei', 'Liver nuclei'), ('lung', 'Lung')]
DEPTH4 = ('Observed depth', 'One-quarter depth', 'One-eighth depth', '1,000-count depth')
SKY, PINK, RED = '#c3dcec', '#f6cfcb', '#e0454c'                    # observed depth, one-eighth depth, outside the preset criterion


def f1(task, a, cfg, metric='f1'):
    if cfg == 'm12' and a == 'linear' and 'm2' in D['tasks'][task]['linear']:
        cfg = 'm2'                                                  # LR: ReAcq-Match on a standard-trained model
    return D['tasks'][task][a].get(cfg, {}).get(metric)


def mean5(task, cfg, j, group=None):
    vals = []
    for a in ARCH:
        c = 'm2' if (cfg == 'm12' and a == 'linear' and 'm2' in D['tasks'][task]['linear']) else cfg
        r = D['tasks'][task][a][c]
        vals.append(r['per_group'][group][j] if group else r['f1'][j])
    return float(np.mean(vals))


def tool(task, b, j, group=None):
    r = D['baselines'][task][b]
    return r['per_group'][group][j] if group else r['f1'][j]


def letter(ax, s, x=-0.12, y=1.03):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=13, fontweight='bold', va='bottom', ha='left')


def spines(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def points(ax, xs, ys, key, **kw):
    lab, c, m = STY[key]
    ax.plot(xs, ys, color=c, marker=m, label=lab, markeredgecolor='white', markeredgewidth=0.6, **kw)


def handles(keys):
    return [Line2D([], [], color=STY[k][1], marker=STY[k][2], label=STY[k][0], markeredgecolor='white', markeredgewidth=0.6, markersize=7,
                   linestyle='none') for k in keys]


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=0.05)
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', pad_inches=0.05, dpi=300)
    plt.close(fig)
    print('wrote', OUT / f'{name}.pdf')


# ---------------------------------------------------------------- Fig. 3: lower depth and measurement parameters of the queries
def fig3():
    fig = plt.figure(figsize=(MW, 4.3))
    ax = fig.add_axes([0.07, 0.13, 0.265, 0.72])
    for a in ARCH:
        ax.plot(range(3), f1('liver', a, 'plain')[:3], color=MCOL[a], marker=MMARK[a], label=ANAME[a], markeredgecolor='white', markeredgewidth=0.6)
    ax.set_xticks(range(3)); ax.set_xticklabels(['Observed', '1/4', '1/8']); ax.set_xlabel('Query depth')
    ax.set_ylabel('Macro F1 (%)'); ax.set_ylim(50, 100); ax.set_xlim(-0.2, 2.2); spines(ax)
    ax.legend(loc='upper right', handlelength=1.6, borderaxespad=0.1, labelspacing=0.35)
    ax.set_title('Standard training, liver cohorts'); letter(ax, 'A', x=-0.24)
    groups = [('Liver cohorts', 'liver', ['Edinburgh', 'Narmada', 'Watson', 'Guilliams', 'Thomann', 'AdultT0', 'AdultT1', 'Child']),
              ('Andrews', 'liver', ['AndrewsCell', 'AndrewsNucleus']),
              ('PBMC', 'pbmc', ['DropSeq', 'inDrops', 'SeqWell', 'CELSeq2', 'SmartSeq2'])]
    nice = {'AdultT0': 'Adult, before perfusion', 'AdultT1': 'Adult, after perfusion', 'Child': 'Pediatric',
            'AndrewsCell': 'Whole cells', 'AndrewsNucleus': 'Nuclei', 'DropSeq': 'Drop-seq', 'SeqWell': 'Seq-Well',
            'CELSeq2': 'CEL-Seq2', 'SmartSeq2': 'Smart-seq2 (reads)'}
    g = fig.add_gridspec(3, 3, left=0.625, right=0.99, top=0.85, bottom=0.13, hspace=0.07, wspace=0.16, height_ratios=[8, 2, 5])
    pri, trig = MM['_prior'], {'obs': set(), '8': set()}
    for r, (gname, t, ds) in enumerate(groups):
        axs = [fig.add_subplot(g[r, k]) for k in range(3)]
        amax = 100 * pri[t]['ambient_max']
        for i, d in enumerate(ds):
            for v, off, col in (('obs', -0.2, SKY), ('8', 0.2, PINK)):          # upper bar: observed depth; lower bar: one-eighth depth
                m = MM[t][d][v]
                for axx, val, out, left in ((axs[0], m['depth'], m['depth'] < 0.125, 1 / 64), (axs[1], m['capture_sd'], m['capture_sd'] > 0.5, 0),
                                            (axs[2], 100 * m['ambient'], 100 * m['ambient'] > amax, 0)):
                    axx.barh(i + off, val - left, left=left, height=0.38, color=RED if out else col, edgecolor='#444444', lw=0.45)
                    if out:
                        trig[v].add(d)
        for k, (axx, crit, lim) in enumerate(zip(axs, (0.125, 0.5, amax), ((1 / 64, 256), (0, 1), (0, 3)))):
            if k == 0:
                axx.set_xscale('log', base=2); axx.set_xticks([1 / 8, 1, 8, 64]); axx.set_xticklabels(['1/8', '1', '8', '64']); axx.minorticks_off()
            else:
                axx.set_xticks([(0, 0.5, 1), (0, 1, 2, 3)][k - 1]); axx.set_xticklabels([('0', '0.5', '1'), '0123'][k - 1])
            axx.set_xlim(*lim); axx.set_ylim(len(ds) - 0.45, -0.55); axx.axvline(crit, color='black', ls='--', lw=1.0)
            axx.set_yticks(range(len(ds))); axx.set_yticklabels([nice.get(d, d) for d in ds] if k == 0 else [])
            axx.grid(axis='y', visible=False); axx.tick_params(axis='y', length=0)
            if r < 2:
                axx.tick_params(axis='x', length=0, labelbottom=False)
            if r == 0:
                axx.set_title(('Depth', 'Gene capture', 'Ambient RNA')[k])
            if r == 2:
                axx.set_xlabel(('Library size\nratio', 'Gene capture\nSD', 'Excess ambient\nRNA level (%)')[k])
        tr = axs[0].get_yaxis_transform()
        axs[0].plot([-1.72, -1.72], [-0.45, len(ds) - 0.55], transform=tr, color='#333333', lw=1.0, clip_on=False)
        axs[0].text(-1.80, (len(ds) - 1) / 2, gname, transform=tr, rotation=90, ha='right', va='center', fontsize=9, fontweight='bold')
        if r == 0:
            letter(axs[0], 'B', x=-2.12, y=1.045)
    hs = [Patch(fc=SKY, ec='#444444', lw=0.45, label='Observed depth'), Patch(fc=PINK, ec='#444444', lw=0.45, label='One-eighth depth'),
          Patch(fc=RED, ec='#444444', lw=0.45, label='Outside criterion'), Line2D([], [], color='black', ls='--', lw=1.0, label='Preset criterion')]
    fig.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.69, 0.985), ncol=4, handlelength=1.4, columnspacing=0.9, handletextpad=0.4, fontsize=8.6)
    save(fig, 'fig3')
    return dict(obs=sorted(trig['obs']), v8=sorted(trig['8']))


# ---------------------------------------------------------------- Fig. 4: gain of ReAcq over standard training per task and model type
def fig4():
    cmap = LinearSegmentedColormap.from_list('gain', ['#e58a80', '#f4f4f4', '#9fcbe3', '#3f8fc4', '#1f5fa0'])
    M = np.array([[[f1(t, a, 'm12')[k] - f1(t, a, 'plain')[k] for a in ARCH] for t, _ in TASKS6] for k in range(4)])
    pr = lambda x: float(f'{x:.1f}')                                  # value as printed in Table S7; the printed gains are differences of these
    G = np.array([[[pr(f1(t, a, 'm12')[k]) - pr(f1(t, a, 'plain')[k]) for a in ARCH] for t, _ in TASKS6] for k in range(4)])
    lo, hi = -5, 35
    assert lo < M.min() and M.max() < hi
    cmap = LinearSegmentedColormap.from_list('gain', [(0, '#e58a80'), (0.5, '#f5f5f5'), (0.68, '#b5d6e8'), (0.86, '#4f9bcb'), (1, '#1f5fa0')])
    norm = TwoSlopeNorm(vmin=lo, vcenter=0, vmax=hi)                  # neutral gray at zero; blue: gain, red: loss
    fig, axes = plt.subplots(2, 2, figsize=(MW, 4.9), sharex=True, sharey=True)
    pos = {}
    for k, ax in enumerate(axes.flat):
        im = ax.imshow(M[k], cmap=cmap, norm=norm, aspect='auto')
        pos[DEPTH4[k]] = f'{int((M[k] > 0).sum())}/{M[k].size}'
        for i in range(6):
            for j in range(5):
                g = G[k, i, j]; s = f'{round(g, 1) + 0.0:.1f}'.replace('-', '−')      # + 0.0: no minus sign before 0.0
                ax.text(j, i, s, ha='center', va='center', fontsize=9, color='white' if M[k, i, j] > 21 else 'black')
        ax.set_xticks(range(5)); ax.set_xticklabels([AWRAP[a] for a in ARCH]); ax.set_yticks(range(6)); ax.set_yticklabels([n for _, n in TASKS6])
        ax.set_xticks(np.arange(-0.5, 5), minor=True); ax.set_yticks(np.arange(-0.5, 6), minor=True)
        ax.grid(False); ax.grid(which='minor', color='white', lw=1.4); ax.tick_params(which='both', length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f'{DEPTH4[k]} (gain in {pos[DEPTH4[k]]})'); letter(ax, 'ABCD'[k], x=-0.42 if k % 2 == 0 else -0.06)
    fig.subplots_adjust(left=0.155, right=0.895, top=0.94, bottom=0.10, wspace=0.10, hspace=0.20)
    cb = fig.colorbar(im, cax=fig.add_axes([0.915, 0.10, 0.017, 0.84]), ticks=[-5, 0, 10, 20, 30], spacing='proportional')
    cb.set_label('Gain in macro F1 (percentage points)'); cb.outline.set_linewidth(0.6)
    save(fig, 'fig4')
    return pos


# ---------------------------------------------------------------- Fig. 5: held-out lung studies
def fig5():
    studies = ['Krasnow_2020', 'Seibold_2020', 'Lafyatis_Rojas_2019', 'Teichmann_Meyer_2019', 'Barbry_Leroy_2020']
    short = ['Krasnow\n2020', 'Seibold\n2020', 'Lafyatis–\nRojas 2019', 'Teichmann–\nMeyer 2019', 'Barbry–\nLeroy 2020']
    fig = plt.figure(figsize=(MW, 3.5))
    ax = fig.add_axes([0.07, 0.29, 0.46, 0.62]); x = np.arange(5)
    for o, k in zip(np.linspace(-0.3, 0.3, 6), METHODS):              # discrete studies: dodged markers, no connecting lines
        points(ax, x + o, [tool('lung', k, 2, s) if k in TOOLS else mean5('lung', k, 2, s) for s in studies], k, zorder=3, linestyle='none',
               markersize=7.5)
    ax.set_ylabel('Macro F1 (%)'); ax.set_ylim(0, 100); ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8.6); ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.5, 4.5); ax.grid(axis='x', visible=False); ax.set_title('Held-out studies, one-eighth depth'); spines(ax)
    for v in x[1:] - 0.5:
        ax.axvline(v, color='#e3e3e3', lw=0.8, zorder=0)
    ax.legend(handles=handles(METHODS), loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3, columnspacing=1.2, handletextpad=0.2)
    letter(ax, 'A', x=-0.14)
    # B: cell type proportion error per donor at one-eighth depth, standard training versus ReAcq
    bx = fig.add_axes([0.70, 0.29, 0.215, 0.62]); L = EX['donors_lung']
    for i, a in enumerate(ARCH):
        for cfg, off, k in (('standard', -0.2, 'plain'), ('full', 0.2, 'm12')):
            b = bx.boxplot([v[2] for v in L[a][cfg]], positions=[i + off], orientation='horizontal', widths=0.33, patch_artist=True, showfliers=False)
            plt.setp(b['boxes'], facecolor=STY[k][1], alpha=0.55, edgecolor='black', linewidth=0.8)
            plt.setp(b['whiskers'] + b['caps'] + b['medians'], color='black', linewidth=0.9)
        bx.text(1.05, i, f"{int(L[a]['n_lower'][2])}/{L[a]['n']}", transform=bx.get_yaxis_transform(), va='center')
    bx.set_yticks(range(5)); bx.set_yticklabels([AWRAP[a] for a in ARCH]); bx.grid(axis='y', visible=False); bx.set_ylim(4.5, -0.5); bx.set_xlim(0, None)
    bx.tick_params(axis='y', length=0); bx.set_xlabel('Cell type proportion error (%)'); bx.set_title('39 donors, one-eighth depth'); spines(bx)
    bx.legend(handles=[Patch(fc=STY[k][1], alpha=0.55, ec='black', label=STY[k][0]) for k in ('plain', 'm12')], loc='upper center',
              bbox_to_anchor=(0.45, -0.24), ncol=2, columnspacing=1.0, handlelength=1.2, handletextpad=0.4)
    letter(bx, 'B', x=-0.52)
    save(fig, 'fig5')
    return {a: [int(L[a]['n_lower'][2]), L[a]['n']] for a in ARCH}


# ---------------------------------------------------------------- Fig. 6: case study, liver nuclei
CT_COL = {'Hepatocyte': '#bdbdbd', 'Cholangiocyte': '#4fae54', 'Stellate': '#f4845f', 'Endothelial': '#3bb3b3', 'Macrophage': '#2f4b9b',
          'T': '#e9a23b', 'NK': '#dd6fb1', 'B': '#7b4fc9', 'Plasma': '#3f9bea', 'Erythroid': '#b3202c'}


def fig6():
    names = NC['classes']; y = np.array(NC['y']); U = np.array(NC['umap'])
    fig = plt.figure(figsize=(MW, 5.9)); out = {}
    order = np.argsort(y == names.index('Hepatocyte'))[::-1]          # hepatocytes first (background)
    x0, y0 = U.min(0); x1, y1 = U.max(0)
    for k, (lab, title) in enumerate((('y', 'True cell types'), ('pred_standard_1_8', 'Standard training, one-eighth depth'),
                                      ('pred_reacq_1_8', 'ReAcq, one-eighth depth'))):
        ax = fig.add_axes([0.015 + k * 0.332, 0.535, 0.315, 0.385])
        lv = y if lab == 'y' else np.array(NC[lab]); wrong = lv != y; ok = order[~wrong[order]]
        ax.scatter(U[ok, 0], U[ok, 1], s=1.0, c=[CT_COL[names[c]] for c in lv[ok]], linewidths=0, rasterized=True)
        if wrong.any():
            w = np.flatnonzero(wrong); out[lab] = int(wrong.sum())
            ax.scatter(U[w, 0], U[w, 1], s=9, c=[CT_COL[names[c]] for c in lv[w]], edgecolors='black', linewidths=0.45, rasterized=True)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.set_xlabel('UMAP 1', fontsize=8.5)
        if k == 0:
            ax.set_ylabel('UMAP 2', fontsize=8.5)
        ax.set_xlim(x0 - 0.05 * (x1 - x0), x1 + 0.05 * (x1 - x0)); ax.set_ylim(y0 - 0.05 * (y1 - y0), y1 + 0.05 * (y1 - y0)); spines(ax)
        ax.set_title(title + '\n' + (f'{len(y):,} nuclei' if k == 0 else f'{int(wrong.sum())} nuclei mislabeled (circled)'), fontsize=9.5)
        if k == 0:
            for c in np.unique(y):                                    # direct labels, joined to the four small clusters by thin lines
                med = np.median(U[y == c], 0); lx, ly, ha = LABEL_AT[names[c]]; small = (y == c).sum() < 150
                ax.annotate(names[c], med, xytext=(x0 + lx * (x1 - x0), y0 + ly * (y1 - y0)), ha=ha, va='center', fontsize=8.8,
                            arrowprops=dict(arrowstyle='-', lw=0.6, color='#555555', shrinkA=0, shrinkB=1) if small else None)
        letter(ax, 'ABC'[k], x=-0.02, y=1.06)
    # D, E: confusion matrices at one-eighth depth (mean of five model types and three seeds)
    C = EX['nuclei_confusion']; pr = C['present']
    cols = [i for i in range(len(names)) if any(C[k]['1/8'][r][i] > 0 for k in ('standard', 'reacq') for r in range(len(pr)))]
    for k, (key, title) in enumerate((('standard', 'Standard training,\none-eighth depth'), ('reacq', 'ReAcq,\none-eighth depth'))):
        ax = fig.add_axes([0.165 + k * 0.222, 0.115, 0.205, 0.285]); M = np.array(C[key]['1/8'])[:, cols]
        im = ax.imshow(M, cmap='Blues', vmin=0, vmax=100, aspect='auto')
        for i in range(M.shape[0]):
            for jj in range(M.shape[1]):
                if round(M[i, jj]) >= 5:
                    ax.text(jj, i, f'{M[i, jj]:.0f}', ha='center', va='center', fontsize=7.6, color='white' if M[i, jj] > 60 else 'black')
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([names[c] for c in cols], rotation=55, ha='right', rotation_mode='anchor', fontsize=8)
        ax.set_yticks(range(len(pr))); ax.set_yticklabels([f'{names[c]} ({n:,})' for c, n in zip(pr, C['cells'])] if k == 0 else [], fontsize=8.4)
        ax.grid(False); ax.tick_params(length=0); ax.set_title(title, fontsize=9.5); ax.set_xlabel('Predicted cell type')
        if k == 0:
            ax.set_ylabel('True cell type (nuclei)')
        letter(ax, 'DE'[k], x=-0.80 if k == 0 else -0.05, y=1.10)
    cb = fig.colorbar(im, cax=fig.add_axes([0.60, 0.115, 0.010, 0.285]), ticks=[0, 50, 100]); cb.set_label('% of true cell type', fontsize=8.4, labelpad=0)
    cb.outline.set_linewidth(0.6); cb.ax.tick_params(labelsize=8)
    # F: gene capture estimated by ReAcq-Match versus computed from the true labels
    ax = fig.add_axes([0.745, 0.115, 0.245, 0.285])
    est, labv, genes = np.array(CG['est_nuc']), np.array(CG['lab_nuc']), CG['genes']
    rp = np.array([g.startswith(('RPL', 'RPS')) and g not in ('RPL22L1', 'RPS27L') for g in genes])
    ax.plot((-4.3, 2.8), (-4.3, 2.8), color='black', ls='--', lw=0.9)
    ax.scatter(labv[~rp], est[~rp], s=9, color='#a3a3a3', linewidths=0, label='Other genes')
    ax.scatter(labv[rp], est[rp], s=24, color=RED, edgecolors='black', linewidths=0.5, zorder=3, label='Ribosomal protein genes')
    # gene names in a column right of the ribosomal protein genes, in the order of the points and joined to them by thin lines
    ii = np.flatnonzero(rp); xl, yt, dy = labv[ii].max() + 0.75, est[ii].max() - 0.05, 0.50
    for n, i in enumerate(sorted(ii, key=lambda i: -est[i])):
        ax.annotate(genes[i], (labv[i], est[i]), xytext=(xl, yt - n * dy), fontsize=8.2, ha='left', va='center',
                    arrowprops=dict(arrowstyle='-', color='#444444', lw=0.6, relpos=(0, 0.5), shrinkA=2, shrinkB=3))
    ax.set_xlim(-4.3, 2.8); ax.set_ylim(-4.6, 2.2); ax.set_xticks([-4, -2, 0, 2]); ax.set_yticks([-4, -2, 0, 2]); spines(ax)
    ax.set_xlabel('From true labels'); ax.set_ylabel('Estimated by ReAcq-Match', labelpad=1); ax.set_title('Log gene capture\nof the nuclei', fontsize=9.5)
    ax.text(0.04, 0.97, f"Pearson $r$ = {CG['corr']['nuc']['pearson']:.2f}", transform=ax.transAxes, va='top', fontsize=9, bbox=dict(fc='white', ec='none', pad=1))
    ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.20), handletextpad=0.1, borderaxespad=0.2, labelspacing=0.25, fontsize=8.4)
    letter(ax, 'F', x=-0.24, y=1.10)
    save(fig, 'fig6')
    return out


# position of each cell type name (fractions of the UMAP ranges) and horizontal alignment
LABEL_AT = {'Hepatocyte': (.83, .13, 'center'), 'Cholangiocyte': (.29, .72, 'left'), 'Stellate': (.36, .54, 'left'), 'Endothelial': (.13, .36, 'center'),
            'Macrophage': (.19, .94, 'left'), 'T': (.02, .77, 'center'), 'NK': (.02, .69, 'center'), 'B': (.02, .61, 'center'), 'Plasma': (.29, .625, 'left')}
NL = ['vit', 'cnn', 'gst', 'mlp']
ABL = {'plain': lambda a: D['tasks']['liver'][a]['plain'], 'm1': lambda a: D['tasks']['liver'][a]['m1'],
       'fixed': lambda a: D['extra']['liver_ablation'][a]['fixed_params_same_operator'], 'm12': lambda a: D['extra']['liver_ablation'][a]['m12']}


# ---------------------------------------------------------------- Fig. 7: ablation on the liver cohorts per depth
def fig7():
    fig = plt.figure(figsize=(MW * 0.84, 3.5)); ax = fig.add_axes([0.09, 0.14, 0.63, 0.83]); out = {}
    for k in ('plain', 'm1', 'fixed', 'm12'):
        v = np.mean([ABL[k](a)['f1'] for a in NL], 0); out[k] = [float(x) for x in v]; _, c, m = STY[k]
        kw = dict(color=c, marker=m, markeredgecolor='white', markeredgewidth=0.6, markersize=7)
        ax.plot(range(3), v[:3], **kw); ax.plot([3], v[3:], linestyle='none', **kw)      # 1,000-count depth is not a step of the series
        for x in range(4):
            xy, ha, va = ((-8, 0), 'right', 'center') if x in (0, 3) else ((0, 7), 'center', 'bottom') if k == 'm12' else ((0, -7), 'center', 'top')
            ax.annotate(f'{v[x]:.1f}', (x, v[x]), xytext=xy, textcoords='offset points', ha=ha, va=va, fontsize=9)
        ax.annotate(STY[k][0], (3, v[3]), xytext=(9, 0), textcoords='offset points', ha='left', va='center', annotation_clip=False,
                    fontweight='bold' if k == 'm12' else 'normal')
    ax.axvline(2.5, color='#bdbdbd', lw=0.8, ls=':')
    ax.set_xticks(range(4)); ax.set_xticklabels(['Observed', '1/4', '1/8', '1,000']); ax.set_xlabel('Query depth'); ax.set_xlim(-0.4, 3.15)
    ax.set_ylim(60, 80.5); ax.set_yticks([60, 65, 70, 75, 80]); ax.set_ylabel('Macro F1 (%)'); ax.grid(axis='x', visible=False); spines(ax)
    save(fig, 'fig7')
    return out


if __name__ == '__main__':
    r = fig3(); b = fig4(); s = fig5(); w = fig6(); e = fig7()
    (OUT / 'figure_facts.json').write_text(json.dumps(dict(triggered_preset_criteria=r, gain_over_standard_positive=b, lung_donors_lower_1_8=s,
                                                           mislabeled_nuclei_mlp_seed17=w, ablation_liver_mean4=e), indent=1))
