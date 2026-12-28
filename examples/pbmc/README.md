# PBMC example

`run_example.py` trains on `reference_10x.h5ad`, annotates `query_dropseq_low_depth.h5ad` and writes the results to `output/`.

| file | content |
|---|---|
| `reference_10x.h5ad` | 2,993 cells measured with 10x Chromium, at most 400 per cell type |
| `query_dropseq_low_depth.h5ad` | 2,500 cells measured with Drop-seq, downsampled to one-eighth of their depth |

Both are subsets of the PBMC data of Ding et al., Nature Biotechnology 2020 (GEO GSE132044), with the cell types of the authors. They
hold the raw counts of the 805 genes of the PBMC panel (selected from the scMapNet marker database, Yu et al., Journal of Advanced
Research 2026, CC BY-NC 4.0), and `obs["library_size"]` holds the library sizes over all genes. The example
shows how the software is used; the results of the paper are based on all cells, three seeds and five technologies.
