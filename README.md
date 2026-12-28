# ReAcq

Cell type annotation for single-cell and single-nucleus RNA sequencing that is robust to differences in sequencing depth, gene
capture and ambient RNA.

This is the software of the paper "ReAcq: Simulating Measurement Shifts for Robust Cell Type Annotation in Single-Cell RNA
Sequencing" (Yang Li and Tsuyoshi Kato).

A classifier trained on a labeled reference loses accuracy when the query cells were measured differently. ReAcq addresses this
in two phases:

1. **ReAcq-Rand** trains the classifier on the reference cells and on re-acquired copies of them, simulated at random sequencing
   depths, gene capture and ambient RNA levels.
2. **ReAcq-Match** estimates the measurement shift of a query from its unlabeled cells, simulates the same shift on the reference
   cells and adapts a copy of the classifier to the query.

Both use **AcqSim**, a simulator that works on real labeled cells. ReAcq needs a labeled reference and the raw counts of the
query. It needs no labels of the query and no pretraining on
large collections of cells.

## Installation

Python 3.10 or later. In the folder of this file:

```bash
pip install .
```

The CNN also needs torchvision: `pip install ".[cnn]"`. A GPU is used if PyTorch finds one, but the default model also runs on a
CPU.

### Marker gene panels of the paper

The panels of the paper (liver, lung, pancreas and PBMC) consist of marker genes of the scMapNet marker database (Yu et al., Journal
of Advanced Research 2026). Its authors provide it under the license CC BY-NC 4.0 (non-commercial use), and it is not part of this
package. Download two files from [their repository](https://github.com/Yuz7/scMapNet) into one folder:

- [marker_location.csv](https://raw.githubusercontent.com/Yuz7/scMapNet/831e18db7fb3a1a17c627954cfb8ba731395345b/treemap/marker_location.csv)
- [ensemble_ID_transfer_new.csv](https://raw.githubusercontent.com/Yuz7/scMapNet/831e18db7fb3a1a17c627954cfb8ba731395345b/treemap/ensemble_ID_transfer_new.csv)

Then create the panels:

```bash
reacq panels FOLDER          # writes panels/liver.json, lung.json, pancreas.json and pbmc.json
```

This step is not needed if you use a panel of your own or `"auto"` (see [Gene panels](#gene-panels)).

## Quick start

```python
import anndata as ad
from reacq import ReAcq

reference = ad.read_h5ad("reference.h5ad")          # raw counts, cell types in obs["cell_type"]
query = ad.read_h5ad("query.h5ad")                  # raw counts

model = ReAcq("panels/liver.json").fit(reference, "cell_type")
result = model.annotate(query)

result.labels                                       # cell type of every query cell
result.confidence                                   # probability of this cell type
result.shift.summary()                              # estimated measurement shift of the query
result.shift.genes                                  # estimated log gene capture of every panel gene
result.proportions(query.obs["donor"])              # cell type proportions of every donor
```

The same from the command line:

```bash
reacq fit reference.h5ad --labels cell_type --panel panels/liver.json --out model.pt
reacq annotate model.pt query.h5ad --samples donor --out results
```

`results/` then holds `annotation.csv` (one row per cell), `shift.json`, `gene_capture.csv` and `proportions.csv`. Add `--h5ad` for a
copy of the query with the predicted cell types. `reacq fit --help` and `reacq annotate --help` list all options.

**Example with data.** `python examples/pbmc/run_example.py` annotates Drop-seq blood cells at one-eighth of their depth with a 10x
Chromium reference. It takes about one minute on a CPU and needs no download.

## Input

- **Raw counts** (non-negative integers), cells x genes: an AnnData object, a pandas data frame or a matrix with `genes=[...]`. If the
  counts are in a layer, pass `layer="counts"`. Normalized or corrected values are rejected, because ReAcq models the counts.
- **All measured genes.** The library size of a cell is the sum over all genes. If your file holds only a subset of the genes, pass
  the original library sizes with `library="name of the obs column"`.
- **Gene names** of the same kind in the data and in the panel. The panels of the paper use human gene symbols. If the symbols are in
  a column of `var`, pass `gene_column="..."`.
- **One protocol per call.** ReAcq-Match estimates one shift per query, so annotate data sets measured with different protocols
  separately.

## Gene panels

The classifier reads a panel of marker genes. The first argument of `ReAcq` is one of:

| panel | use |
|---|---|
| `"panels/liver.json"`, `"panels/lung.json"`, `"panels/pancreas.json"`, `"panels/pbmc.json"` | the panels of the paper, created as described under [Installation](#marker-gene-panels-of-the-paper) |
| list of genes or `.txt` file | your own panel |
| dictionary `{cell type: [marker genes]}` or `.json` file | your own panel with the markers of each cell type (needed by `"vit"` and `"cnn"`) |
| `"auto"` | markers selected from the reference; a convenience that was not evaluated in the paper |

The cell types are always those of the reference labels.

## Models

| `model=` | network |
|---|---|
| `"mlp"` (default) | multilayer perceptron |
| `"linear"` | logistic regression; ReAcq consists of ReAcq-Match alone |
| `"gst"` | gene-set transformer; needs `gene_sets=`, a GMT file (the paper used the Reactome sets of MSigDB) |
| `"vit"`, `"cnn"` | vision transformer and ResNet-18 on the marker image; a GPU is recommended |
| a function `(n_genes, n_types) -> torch.nn.Module` | your own network, which maps the panel features (cells x genes) to logits (cells x types) |

The default settings are those of the paper. They can be changed by name, for example `ReAcq("panels/liver.json", match_steps=300)`; see
`src/reacq/settings.py`. `training="standard"` replaces ReAcq-Rand with standard training, and `model.predict(query)` skips
ReAcq-Match.

## Reading the estimated shift

| value | meaning |
|---|---|
| `library_size_ratio` | median library size of the query divided by that of the reference |
| `capture_sd` | standard deviation of the estimated log gene capture; larger values mean stronger differences between genes |
| `excess_ambient` | ambient RNA level of the query minus that of the reference (not below 0) |
| `confident_share` | share of query cells with a confident pseudo-label; the estimates use only these cells |
| `cell_types_capture`, `cell_types_ambient` | number of cell types that entered the two estimates |

In `gene_capture.csv`, a negative `log_capture` marks a gene that the query protocol captured less well than the reference protocol,
relative to the median gene. Biological differences that affect all cell types enter this estimate as well.

## AcqSim on its own

```python
from reacq import simulate

# one-eighth depth and an ambient RNA level of 5%
counts, library = simulate(adata.X, depth=0.125, ambient=0.05, seed=0)
```

`reacq simulate cells.h5ad --depth 0.125 --ambient 0.05 --out low_depth.h5ad` does the same for a file.

## Limits

- Every query cell receives one of the reference cell types. Cell types absent from the reference are not detected.
- The estimates rely on confident pseudo-labels. ReAcq warns when fewer than two cell types have enough confident cells.
- A saved model contains the panel counts of the reference cells, because ReAcq-Match needs them. Consider this before you share a
  model trained on data with restricted access.

## Reproducing the paper

`reproduction/` holds the code, configurations and per-cell predictions behind every number, table and figure of the paper; start with
`reproduction/README.md`. The `reacq` package implements the same method as `reproduction/exp/rmap.py`.

## Tests

```bash
pip install ".[test]"
pytest
```
