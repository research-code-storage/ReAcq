# How every number in the paper is computed

All values come from per-cell predictions (`runs/<run>/preds/<query>-<seed>.npz`) through the scripts in `exp/`.
`python verify.py` repeats the whole chain and checks that it reproduces the shipped results exactly.

```
data/ (caches) ─────────► exp/paper_datasets.py ──────► results/datasets.json ────────┐
runs/<run>/preds/*.npz ──► exp/paper_data.py ──────────► results/paper_numbers.json ──► exp/paper_tables.py  ──► Tables 1–5, S1–S14
                      └──► exp/analysis_paper_extra.py ─► results/analysis_paper_extra.json ─┤
results/analysis_measurement_map.json (exp/analysis_measurement_map.py, needs data) ─────────┼► exp/paper_figures.py ► Figs. 3–7
results/analysis_capture_genes.json, analysis_nuclei_case.json (need data) ──────────────────┤
results/bench_time.json (exp/bench_time.py, needs GPU) ──────────────────────────────────────┘
results/paper_numbers.json + the two analyses ──► exp/paper_text_numbers.py ──► results/text_numbers.json (numbers in the text)
```

## 1. Prediction files

Each file holds one query dataset (cohort, study or technology) and one training seed (17, 37 or 71):

| array | content |
|---|---|
| `pred` | predicted class index, one column per depth, in the order observed, one-quarter, one-eighth and 1,000-count depth |
| `y` | true class index (labels harmonized to the reference classes) |
| `donor` | donor identifier |
| `trained` | lung only: whether each cell type occurs in that run's reference |

The downsampled counts are fixed binomial draws made once per query (`data/draws/<query>-{4,8,a1000}.npz`, made by the
`exp/prep_*.py` scripts) and shared by every method: each count of a cell (a molecule for UMI data, a read for
Segerstolpe, Lawlor and Smart-seq2) is kept with probability 1/4 or 1/8, or with probability min(1, 1000/L) for a cell of
library size L. Each downsampled query was drawn once.

## 2. Metrics (`exp/paper_data.py`, function `score`)

For one query, one seed and one depth:

* **macro F1** = mean over the cell types present in the query's true labels of F1 = 2TP / (2TP + FP + FN);
* **macro precision** and **macro recall** (stored as `precision` and `recall`) = the same mean of TP / (TP + FP), which is 0 for a cell
  type that is never predicted, and of TP / (TP + FN);
* **overall accuracy** (stored as `acc`) = share of cells whose predicted cell type equals the true cell type.

In the leave-one-out tasks, cells of cell types absent from the reference are removed before scoring: in the lung with the
stored `trained` mask; in the pancreas with the types that occur in the true labels of the other two datasets (function
`known`; this removes the 55 Baron macrophages, a type absent from Segerstolpe and Lawlor). Values are averaged over the
three seeds for each query, then over the queries of the task:

| task (`paper_numbers.json` key) | queries averaged |
|---|---|
| `liver` | Edinburgh, Narmada, Watson, Guilliams, Thomann, AdultT0, AdultT1, Child |
| `pancreas` | Baron, Segerstolpe, Lawlor (each tested with a model trained on the other two) |
| `pbmc` | DropSeq, inDrops, SeqWell, CELSeq2, SmartSeq2 (model trained on 10x) |
| `cells` / `nuclei` | AndrewsCell / AndrewsNucleus (liver models) |
| `lung` | Krasnow_2020, Seibold_2020, Lafyatis_Rojas_2019, Teichmann_Meyer_2019, Barbry_Leroy_2020 |

All values are stored as unrounded percentages: `tasks/<task>/<model>/<configuration>/{f1, acc, precision, recall}` = four values
(observed, one-quarter, one-eighth and 1,000-count depth), and `per_group` holds the per-query macro F1. Tables, figures and the text round once, when
printing. Models: `vit`, `cnn`, `gst`, `mlp`, `linear`.
Configurations: `plain` (standard training), `drop` (random gene dropout), `m1` (ReAcq-Rand), `m12`
(ReAcq-Rand + ReAcq-Match) and, for logistic regression, `m2` (ReAcq-Match applied to the standard-trained model). **"ReAcq" in the paper = `m12`, except for logistic
regression, where it is `m2`.** Baselines: `baselines/<task>/{singler, celltypist, scnym}`. SingleR is deterministic and was run
once for liver, pancreas, PBMC and Andrews; in the lung it was trained once per seed on the same capped reference as the
other methods. CellTypist and scNym were trained once per seed everywhere; scNym trains one model per query, depth
and seed, because it uses the unlabeled query cells.

`run_matrix.csv` lists, for every run, what it is used for in the paper and the command that re-creates it.

### Equations and code

| equation | content | code |
|---|---|---|
| Eq. 1 | AcqSim | `rmap.acquire` (`acq_mode`: `measure` = ReAcq-Rand range, u = 0; `cal` = estimated parameters, u = 1); depth: `rmap.draw_retention` |
| Eq. 2 | ReAcq-Rand objective | `rmap.vector_step` (vector models and gene-set transformer), `rmap.image_step` (ViT, CNN), `rmap.centered_ms` |
| Eq. 3 | ambient RNA level of the query (cell types with at least 20 confident query cells) and of the reference (cell types with at least 20 reference cells) | `rmap.envelope`, called by `rmap.identify` |
| Eq. 4, Eqs. S1-S3 | log expression ratio, random-effects pooling and prior (cell types that meet both requirements) | `rmap.identify` |
| Eq. 5 | ReAcq-Match objective | `rmap.calibrate`, `rmap.query_loss`, `rmap.set_query_labels` |
| Eq. 6 | precision, recall and F1 score of a cell type; macro values and overall accuracy (Section 2.5) | `paper_data.score` |
| Section 2.5 | cell type proportion error of a donor (total variation distance) | `exp/analysis_paper_extra.py` |

## 3. Figures

| item | values | source |
|---|---|---|
| Fig. 1 | workflow schematic, no data | `exp/paper_fig1.py` (`fig1`) |
| Fig. 2 | framework schematic with the training objectives, no data | `exp/paper_fig1.py` (`fig2`) |
| Fig. 3A | `tasks/liver/<model>/plain/f1`, observed, one-quarter and one-eighth depth | `paper_figures.fig3` |
| Fig. 3B | `analysis_measurement_map.json`: `depth` = median query library / median reference library (observed and one-eighth depth); `capture_sd` = standard deviation of the estimated log gene capture over genes expressed in the reference; `ambient` = excess ambient RNA level (estimate of the query minus estimate of the reference, not below 0). Preset criteria: library size ratio (`depth`) below 1/8 (lowest relative depth of the ReAcq-Rand range), capture SD above 0.5 (SD of the ReAcq-Rand prior), ambient above 0.1 x the median share of the reference library on the panel (`_prior/<task>/ambient_max`). A query triggers a criterion if capture SD > 0.5 or ambient > criterion (observed), or library size ratio < 1/8, capture SD > 0.5 or ambient > criterion (one-eighth depth). Each panel shows the observed depth (upper bar) and the one-eighth depth (lower bar); a bar is red when it is outside the criterion of its panel. These are diagnostic thresholds on the estimates. Estimates use the estimation step of ReAcq-Match with the seed-17 ReAcq-Rand MLP; `confident`, `classes_capture` and `classes_ambient` are the share of confident query cells and the number of pseudo-classes entering the two estimates | `exp/analysis_measurement_map.py`, `paper_figures.fig3` |
| Fig. 4 | `tasks/<task>/<model>/m12/f1` minus `tasks/<task>/<model>/plain/f1` (`m2` for logistic regression), four depths; each printed gain is the difference of the two values printed in Table S7; the panel titles count the positive differences | `paper_figures.fig4` |
| Fig. 5A | per-study macro F1 at one-eighth depth: `baselines/lung/<tool>/per_group` and the mean of the five models' `tasks/lung/<model>/<configuration>/per_group` | `paper_figures.fig5` |
| Fig. 5B | `analysis_paper_extra.json/donors_lung/<model>`: per donor (39 donors) the cell type proportion error (total-variation distance 0.5 x sum over cell types of abs(true share - predicted share)), averaged over the three seeds, for standard training and ReAcq at one-eighth depth; right column = number of donors with lower error (`n_lower`) | `exp/analysis_paper_extra.py`, `paper_figures.fig5` |
| Fig. 6A-C | `analysis_nuclei_case.json`: UMAP coordinates of the 21,022 Andrews nuclei (observed-depth log features of the 1,970 panel genes, 30 principal components, umap-learn with 30 neighbors, min_dist 0.3, random_state 0), true labels and the labels at one-eighth depth of the MLP with standard training (`runs/R_mlp_plain_and`) and ReAcq (`runs/R_mlp_m12_and`), seed 17 | `exp/analysis_nuclei_case.py` (needs data), `paper_figures.fig6` |
| Fig. 6D-E | `analysis_paper_extra.json/nuclei_confusion`: row-normalized confusion matrices (% of each true cell type) at one-eighth depth, mean over the five models and three seeds, standard training and ReAcq; values that round to 5% or more are printed | `exp/analysis_paper_extra.py`, `paper_figures.fig6` |
| Fig. 6F | `analysis_capture_genes.json`: per gene expressed in the reference, the log gene capture of the nuclei estimated by ReAcq-Match (`est_nuc`, seed-17 ReAcq-Rand MLP, observed depth, posterior mean centered on the median gene and clipped to [-3, 1]) against the value computed from the true labels (`lab_nuc`: per cell type with >= 20 cells in both datasets, log((query mean + 0.1) / (reference mean + 0.1)) of counts per 10^4, averaged with weights min(n_query, n_reference), centered on the median gene); ribosomal protein genes = RPL*/RPS* except the paralogs RPL22L1 and RPS27L | `exp/analysis_capture_genes.py` (needs data), `paper_figures.fig6` |
| Fig. 7 | liver cohorts, mean of the four non-linear models of `f1` at the four depths for four configurations (`tasks/liver/<model>/{plain, m1}`, `extra/liver_ablation/<model>/{fixed_params_same_operator, m12}`); the same values are in the last block of Table S12 | `paper_figures.fig7` |

## 4. Tables

Supplementary tables are numbered in order of appearance; file names give the content.

| table | content | source |
|---|---|---|
| Table 1 (`table_data.tex`) | per task: reference cells (pancreas: the two other datasets, all cells; lung: capped reference, range over held-out studies) and scored cells summed over the queries, from `datasets.json` | `paper_tables.table_data` |
| Table 2 (`table_metrics.tex`) | `acc`, `precision`, `recall` and `f1` at observed and one-eighth depth, mean over the six tasks of the same task values as in Tables 3 and S4-S6; 95% interval of macro F1 from `analysis_bootstrap.json/six_task_mean/macro_f1` (replicate b = mean over the six tasks of their replicates b); Delta = ReAcq minus standard training (difference of the printed values); bold = highest, underline = second highest value of the column within a depth after rounding | `paper_tables.table_metrics` |
| Table 3 (`table_main.tex`) | per task: macro F1 at observed and one-eighth depth of SingleR, CellTypist, scNym (as stored) and the five-model mean of standard training, random gene dropout and ReAcq; mean over the six tasks; Delta = ReAcq minus standard training (difference of the printed values); bold = highest, underline = second highest value of the row after rounding | `paper_tables.table_main` |
| Table 4 (`table_ablation.tex`) | mean of the ViT and the MLP of `extra/liver_ablation/<model>/{m1, self_training, depth_only, depth_capture, m12}` (liver) and of `extra/real_variants/<task>/<model>/...` averaged over PBMC, Andrews whole cells and nuclei (columns "PBMC and Andrews"), observed and one-eighth depth | `paper_tables.ablation_values` (b), `table_ablation` |
| Table 5 (`table_compute.tex`) | `bench_time.json`: wall-clock seconds for the full training schedule (standard, ReAcq-Rand) and for ReAcq-Match (estimation + 600 adaptation steps + prediction) on 10,000 and 50,000 query cells, timed on the ReAcq-Rand model of each model type; peak GPU memory allocated by PyTorch (`torch.cuda.max_memory_allocated() / 2**30`, GiB); one seed, NVIDIA GeForce RTX 4070 Ti, no other job on the GPU; one untimed warm-up run of every stage (MLP) first, then each stage timed three times and the median reported | `exp/bench_time.py`, `paper_tables.table_compute` |
| Table S1 (`tableS_datasets.tex`) | `datasets.json`: scored cells (cell types present in the reference), donors (PBMC: experiments) and median library size among them; lung: size of the capped reference per held-out study | `exp/paper_datasets.py`, `paper_tables.tableS_datasets` |
| Table S2 (`tableS_estimates.tex`) | `analysis_measurement_map.json` (see Fig. 3B), including the share of confident query cells and the number of pseudo-classes entering the gene capture / ambient RNA estimates | `paper_tables.tableS_estimates` |
| Table S3 (`tableS_semisyn.tex`) | `analysis_semisynthetic.json/summary`: per depth, mean over the five held-out donors and the remaining factor (15 conditions per cell) of the Pearson correlation and slope between estimated and true log gene capture, and of the estimated excess ambient RNA level | `exp/analysis_semisynthetic.py` (CPU, needs `data/`), `paper_tables.tableS_semisyn` |
| Tables S4-S6 (`tableS_liver`, `tableS_platforms`, `tableS_lung`) | for each task and configuration, the mean over the five models of `acc` (overall accuracy), `precision`, `recall` and `f1` at observed and one-eighth depth; SingleR, CellTypist and scNym as stored; bold = highest value of the column within the task (after rounding). | `paper_tables.perf_table` |
| Table S7 (`tableS_every.tex`) | macro F1 of every model type, training configuration, task and depth | `paper_tables.tableS_every` |
| Table S8 (`tableS_cohort.tex`) | `per_group` macro F1: mean of the five models for standard training and ReAcq, and the three tools | `paper_tables.tableS_cohort` |
| Table S9 (`tableS_bootstrap.tex`) | `analysis_bootstrap.json`: ReAcq minus each comparison method (macro F1, difference of the values printed in Table 3) with 95% percentile intervals over 1,000 replicates in which the cells of every query are resampled with replacement (paired across methods, models and seeds), observed and one-eighth depth; `exp/analysis_bootstrap.py` recomputes it on CPU from the shipped predictions | `paper_tables.tableS_bootstrap` |
| Table S10 (`tableS_donors.tex`) | `donors_lung`: donor-averaged cell type proportion error and share of donors with lower error, observed and one-eighth depth | `paper_tables.tableS_donors` |
| Table S11 (`tableS_capture.tex`) | `analysis_capture_genes.json/{lowest_nuc, corr}` (see Fig. 6F); `lab_nuc_vs_cell` = the log ratio computed from the true labels between the Andrews nuclei and whole cells of the same donors | `exp/analysis_capture_genes.py` (needs data), `paper_tables.tableS_capture` |
| Table S12 (`tableS_components.tex`) | `extra/liver_ablation`: variants of ReAcq-Match, with `tasks/liver/<model>/{plain, drop}`; Supplementary Section S11 states every setting in which a row differs from ReAcq (run names in `run_matrix.csv`); last block: mean of the four non-linear models per depth and over the four depths (values quoted in Section 3.6) | `paper_tables.tableS_components` |
| Table S13 (`tableS_realvar.tex`) | `extra/real_variants/<task>/<model>/<variant>/f1` for PBMC, Andrews cells and nuclei, MLP and ViT | `paper_tables.tableS_realvar` |
| Table S14 (`tableS_linear.tex`) | `extra/lambda_liver` (consistency weight 0, 0.1, 0.25, 0.5, 1, 2; 0 = cross-entropy on both views only), observed and one-eighth depth | `paper_tables.tableS_linear` |
| Supplementary S2 (scNym) | `scnym_check.json`: macro F1 of scNym on the pediatric cohort and the Andrews nuclei (seed 17; observed and one-eighth depth) for the configuration used in the benchmark (`no_new_identity`) and the package default (`new_identity_discovery`) | `exp/check_scnym.py` (scNym environment) |
| Supplementary S13 | `analysis_linear.json` (in `paper_numbers.json/analysis_linear`): per seed, Spearman correlations over the genes between the mean squared change of the feature under re-acquisition and the ANOVA F statistic (`spearman_noise_vs_F`) or the weight ratio (`spearman_noise_vs_shrink`), and E\|\|P W (x' - x)\|\|^2 for standard training and ReAcq-Rand (`penalty_exact_*`; Monte Carlo, cells drawn with the training class weights) | `exp/analysis_linear.py` |

## 5. Numbers in the text

`exp/paper_text_numbers.py` recomputes every number quoted in the abstract and the Results and writes them, with the place
where they appear in the manuscript (field `where`), to `results/text_numbers.json`. The entry `abstract` holds the numbers of
the abstract. Conventions:

* "mean" over models = mean of the five models' unrounded task values, rounded to one decimal;
* a difference ("rose by", "gain") of two values printed in the paper = difference of the printed values (one decimal), so that it can be checked against
  the tables; if the two values are not printed (recall gains of Section 3.5, gain of the pediatric cohort from ambient RNA, mean gains in the Discussion,
  scNym check), it is the difference of the unrounded values, rounded to one decimal;
* counts such as "29 of 30" or "108 of 120" = number of task x model (x depth) combinations in which the first method has the
  strictly higher unrounded value (30 = 6 tasks x 5 models; 120 = 6 tasks x 5 models x 4 depths). They describe paired comparisons that share queries, downsampled counts, seeds and tool results;
  they are not independent tests;
* "exceeded a preset criterion" = the rule given for Fig. 3B;
* the case study of the liver nuclei (Section 3.5) quotes `nuclei_case` (recall and confusion at one-eighth depth, five-model means;
  the mislabeled nuclei of the seed-17 MLP are printed in Fig. 6B-C) and `capture_genes` (correlations, ranks and values of the ribosomal protein genes,
  nuclei/whole-cell fold changes computed from the true labels = exp(-log ratio));
* Supplementary Sections S11 and S13 quote numbers from `analysis_linear`, `extra/lambda_liver` and
  `extra/liver_ablation`; they are recomputed in the same file (keys `S11_*`, `S13_*`).

## 6. What needs data or a GPU

`verify.py` uses only the predictions. Re-creating the predictions themselves, the dataset statistics
(`exp/paper_datasets.py`, CPU), the measurement estimates (`exp/analysis_measurement_map.py`, CPU), the gene-capture and
UMAP analyses of the liver nuclei (`exp/analysis_capture_genes.py`, `exp/analysis_nuclei_case.py`), the semi-synthetic
check (`exp/analysis_semisynthetic.py`, CPU), the linear-model analysis
of Supplementary Section S13 (`exp/analysis_linear.py`, run on CPU with `CUDA_VISIBLE_DEVICES=` for the shipped values) and
the runtime table (`exp/bench_time.py`, GPU) needs the expression caches of `ReAcq_data.zip` (see `DATA.md`) and the
commands in `run_matrix.csv`.
