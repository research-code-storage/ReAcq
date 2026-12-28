# ReAcq: reproduction package for review

Code, configurations, per-cell predictions and result files for "ReAcq: Simulating Measurement Shifts for Robust Cell Type Annotation in Single-Cell RNA Sequencing". Names used in the paper: AcqSim = simulated
re-acquisition of a cell (`rmap.acquire`), ReAcq-Rand = re-acquisition consistency during training under the fixed ReAcq-Rand
range, ReAcq-Match = adaptation to a query (parameters estimated from the unlabeled query, `rmap.identify` + `rmap.calibrate`).

## 1. Check the numbers of the paper (CPU, a few minutes, no expression data)

Python 3.10 or later.

```bash
pip install numpy==1.26.4 scipy==1.14.1 matplotlib    # or the full environment of section 3
python verify.py              # recomputes all results from runs/*/preds and compares them with results/
python verify.py --figures    # additionally redraws Figs. 1-7 into verify_out/figures (matplotlib >= 3.10)
```

`verify.py` links `runs/` into a temporary folder; where symbolic links are not permitted (e.g. Windows without developer
mode) it copies the folder instead.

`verify.py` re-runs, in a temporary copy, the scripts that produced the shipped results: per-cell predictions -> metrics
(`exp/paper_data.py`) -> cell type proportions per donor (`exp/analysis_paper_extra.py`) -> numbers quoted in the text
(`exp/paper_text_numbers.py`) -> LaTeX tables (`exp/paper_tables.py`). It prints the number of values compared and every
difference, and ends with `ALL VALUES REPRODUCED` when the recomputation matches. It checks the computation from the
shipped predictions. Nine result files are taken as shipped and not recomputed by `verify.py`:

- eight need expression data or a GPU: `results/datasets.json`, `analysis_measurement_map.json`, `analysis_linear.json`,
  `analysis_semisynthetic.json`, `analysis_capture_genes.json`, `analysis_nuclei_case.json`, `scnym_check.json` and
  `bench_time.json`; the scripts listed in section 2 re-create them;
- `analysis_bootstrap.json` (Table S9) needs only the shipped predictions: `python exp/analysis_bootstrap.py` (CPU, a few
  minutes) recomputes it and overwrites the file.

`COMPUTATION.md` explains how each figure,
table and number in the text is computed and where it is stored, and which function implements each equation. The numbers
of the abstract are in `results/text_numbers.json`, entry `abstract`.

## 2. Contents

| path | content |
|---|---|
| `exp/rmap.py`, `exp/gene_sets.py`, `pkg/code/image_model.py` | all five models with their inputs (gene sets, marker hierarchy), AcqSim, ReAcq-Rand (training objective) and ReAcq-Match (estimation and adaptation); `rmap.DEFAULT` lists every setting with its default value |
| `exp/baseline_singler.py`, `exp/baseline_celltypist.py`, `exp/baseline_scnym.py` | SingleR, CellTypist and scNym on the same panels, reference cells and downsampled counts |
| `exp/setup_scnym_env.sh` | environment for scNym (scnym 0.3.2 on current PyTorch, two patches that do not change the algorithm; see the header of the script) |
| `exp/check_scnym.py` | scNym check of Supplementary Section S2 |
| `exp/analysis_bootstrap.py` | bootstrap intervals of Table S9 (CPU, a few minutes, from the shipped predictions) |
| `exp/prep_*.py` | construction of the data caches and downsampled counts (see `DATA.md`) |
| `exp/build_panels.py`, `pkg/panel_rows.json` | marker gene panels from the downloaded files of the scMapNet marker database (see `DATA.md`) |
| `exp/paper_datasets.py` | dataset statistics of Table 1 and Table S1 (needs `data/`) |
| `exp/analysis_*.py`, `exp/bench_time.py` | measurement estimates (Fig. 3B, Table S2), semi-synthetic check (Table S3), cell type proportions per donor (Fig. 5B) and confusion matrices of the liver nuclei (Fig. 6D-E), gene capture and UMAP of the liver nuclei (Fig. 6, Table S11; need `data/`), linear-model analysis (Supplementary S13), runtime (Table 5) |
| `exp/paper_*.py` | results -> figures, tables and text numbers |
| `runs/<run>/config.json` | configuration of each run: every setting that differs from `rmap.DEFAULT` or that the run uses (`arm`: `fixed` = standard training, `D` = training with a second view, which `acq_mode` sets to `measure` = ReAcq-Rand or `genedrop` = random gene dropout; SingleR, CellTypist and scNym have none; their settings are in the scripts and in the commands of `run_matrix.csv`) |
| `runs/<run>/preds/<query>-<seed>.npz` | per-cell predictions at the four depths (see `COMPUTATION.md`) |
| `run_matrix.csv` | every run: what it is used for in the paper and the command that re-creates it |
| `results/` | `paper_numbers.json`, `text_numbers.json`, analysis outputs, the LaTeX tables and the figure PDFs (`results/figures/SHA256SUMS.txt`: their SHA-256 values; a redrawn PDF contains its creation date, so its hash differs although the figure is the same) |
| `environment/` | `pip freeze` of the Python environments (main, SingleR, scNym) |

### Names in the paper, the code and the result files

Code identifiers, configuration keys and JSON keys were kept, so that the shipped configurations stay valid.

| paper | code and result files |
|---|---|
| standard training; random gene dropout | `plain` (`fixed` in run names); `drop` |
| ReAcq-Rand | `m1`, `module1`, `train_D` |
| ReAcq-Match | `rmap.identify` + `rmap.calibrate`, `module2`, configuration flag `calibrate` |
| ReAcq | `m12` / `full`; logistic regression: `m2` (ReAcq-Match applied to the standard-trained model) |
| observed, one-quarter, one-eighth, 1,000-count depth | `obs`, `1/4`, `1/8`, `1k` (file names of the draws: `4`, `8`, `a1000`); "view" in the code = one of these depths |
| relative depth p; library size ratio (Fig. 3B, Table S2) | `retention` in `rmap.acquire`; `depth` in the estimates |
| gene capture f; its standard deviation | `capture`; `capture_sd` |
| ambient RNA level; excess ambient RNA level | `ambient` |
| overall accuracy | `acc` |
| macro precision, macro recall | `precision`, `recall` |
| cell type proportion error | `donors_lung` (`mean_standard`, `mean_full`, `n_lower`) |
| liver cohorts, liver whole cells, liver nuclei | `liver`, `cells`, `nuclei` |

## 3. Re-run the experiments (GPU)

1. Create the main environment (Linux, Python 3.12, PyTorch 2.5.1 with CUDA 12.1):
   `pip install -r environment/requirements_main.txt --extra-index-url https://download.pytorch.org/whl/cu121`; for
   SingleR only, a second environment with BiocPy `singler` (`environment/requirements_singler.txt`); for scNym only, a
   third environment built by `bash exp/setup_scnym_env.sh` (scnym 0.3.2 pins PyTorch 1.4, which does not run on current
   GPUs; the script installs its code on PyTorch 2.5.1 and applies two patches that leave the algorithm unchanged).
2. Re-running the models needs the expression caches in `ReAcq_data.zip` (1 GB). They are too large for this package and
   are available from the corresponding author of the paper on request. They are derived from the public datasets listed in
   `DATA.md`, which also explains where to put them. Download the external files listed there as well (the ResNet-18
   weights are downloaded automatically) and create the marker gene panels with `python exp/build_panels.py`.
3. Run any line of `run_matrix.csv` from the package root. Every command writes to a new run name (prefix `RERUN_` or tag
   `_rerun`), so the shipped predictions are not overwritten. Point `exp/paper_data.py` to the new names to recompute the
   tables from your own runs.

Settings: three training seeds (17, 37, 71) for every model and for CellTypist and scNym. SingleR is deterministic: outside the lung it
was run once per task (prediction files with seed label 0); in the lung it was trained once per seed on that seed's capped
training set. Runs were made on one NVIDIA GeForce RTX 4070 Ti (12 GB); training times are in Table 5 and depend on the
device. Non-deterministic GPU kernels can make re-runs differ slightly from the shipped predictions (e.g. in the second
decimal of the Supplementary S13 statistics).

ReAcq-Match is run once per query and depth inside the same command (configurations whose `calibrate` flag is
true); it uses the query's unlabeled cells only.
