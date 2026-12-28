# Data

`verify.py` needs no expression data. Re-running the models needs the expression caches in `ReAcq_data.zip` (1 GB). They are
not part of this package and are available from the corresponding author of the paper on request. The archive unpacks into a
folder `ReAcq_reproduction/`: copy the content of that folder into the folder of this file, so that `data/` and `pkg/data/` are
in the same place as `exp/`. All raw data are public (see the sources below). The external files listed at the end, including the
two files of the marker database, are downloaded separately.

## Caches (`data/`)

Each cache `<name>.npz` (reference or query) holds integer counts on the task's gene panel (CSR arrays `data`, `indices`, `indptr`, `shape`), the
whole-library size of every cell (`library`), the harmonized label (`y`) and the donor (`donor`). `draws/<query>-{2,4,8}.npz`
are binomial draws keeping each count with probability 1/2, 1/4 or 1/8, and `draws/<query>-a1000.npz` keeps each count with
probability min(1, 1000/L); all are drawn once with fixed seeds and shared by every method (the 1/2 draws are not used in
the paper; the preparation scripts draw them first from the same random stream, so that the other draws depend on them).

| folder | contents | public source | built by |
|---|---|---|---|
| `data/MacParland.npz` | liver reference, 8,444 cells, 10 classes, 1,970-gene marker panel | MacParland et al., Nat Commun 2018 (GEO GSE115469) | `exp/prep_liver.py` |
| `data/{Edinburgh,Narmada,Watson,Guilliams,Thomann}.npz` | Human Liver Cell Atlas studies, labels mapped to the 10 reference classes | HLiCA, dataset "human liver all cells" (Edgar et al., bioRxiv 2026; CZ CELLxGENE Discover, https://cellxgene.cziscience.com/collections/059202e1-1f1b-483f-9151-f3a25a380c39), saved as `ext/hlica/hlica.h5ad`; the script checks the SHA-256 of the version used | `exp/prep_hlica.py`, `exp/prep_liver.py` |
| `data/{AdultT0,AdultT1,Child}.npz` | adult liver before/after normothermic perfusion; pediatric background liver | Trebo et al., Mol Cancer 2025 (Zenodo 10.5281/zenodo.16939324); Bondoc et al., Commun Biol 2021 (GEO GSE180666) | `exp/prep_liver.py` |
| `data/{AndrewsCell,AndrewsNucleus}.npz` | whole cells and nuclei of donors C58, C70, C72 | Andrews et al., Hepatol Commun 2022 (GEO GSE185477), taken from the HLiCA file above | `exp/prep_paired.py` |
| `data/pancreas/` | Baron (inDrops), Segerstolpe (Smart-seq2), Lawlor (SMARTer); 10 classes; 1,064 marker genes detected in all three datasets | GEO GSE84133; ArrayExpress E-MTAB-5061; GEO GSE86469 | `exp/prep_pancreas.py` |
| `data/pbmc/` | 10x reference and Drop-seq, inDrops, Seq-Well, CEL-Seq2, Smart-seq2 queries; 9 types; 805 genes | Ding et al., Nat Biotechnol 2020 (SeuratData `pbmcsca`; GEO GSE132044) | `exp/prep_paired.py` |
| `data/lung/` | 11 studies of the HLCA core, 16 classes, 1,393 genes | Sikkema et al., Nat Med 2023 (CZ CELLxGENE Discover, HLCA core) | `exp/prep_lung.py` |
| `data/*/draws/` | downsampled counts | -- | prep scripts above and `exp/prep_absdepth.py` |

The marker gene panels come from the scMapNet marker database (Yu et al., J Adv Res 2026), which its authors provide under the
license CC BY-NC 4.0. It is not redistributed here. Download its two files (see "External files") into a new folder `pkg/provenance/` and run

```bash
python exp/build_panels.py
```

The script writes the panel (`panel.csv`) and the marker genes of each cell type (`prior.json`) of the liver to
`pkg/data/MacParland/` and those of the other tissues to `data/lung/`, `data/pancreas/` and `data/pbmc/`. It reads the genes from
the downloaded files; `pkg/panel_rows.json` holds only their row numbers. The liver class list is `pkg/data/classes.json`.

## External files

| file | use | source | sha256 |
|---|---|---|---|
| `pkg/provenance/marker_location.csv` | marker genes of the panels | scMapNet repository, commit `831e18d`: https://raw.githubusercontent.com/Yuz7/scMapNet/831e18db7fb3a1a17c627954cfb8ba731395345b/treemap/marker_location.csv | `402ad0370f0e9dce2470201cbed47868ff44df02f8bb475c2493eb7baa91c281` |
| `pkg/provenance/ensemble_ID_transfer_new.csv` | gene identifiers of the marker genes | scMapNet repository, commit `831e18d`: https://raw.githubusercontent.com/Yuz7/scMapNet/831e18db7fb3a1a17c627954cfb8ba731395345b/treemap/ensemble_ID_transfer_new.csv | `1a0c9a075866f5f830a892927b21be2e354047293e6c6fbf3af1af46848eece9` |
| `ext/msigdb/c2.cp.reactome.v2025.1.Hs.symbols.gmt` | gene sets of the gene-set transformer; not included, download from MSigDB (gsea-msigdb.org) | MSigDB 2025.1.Hs, C2 canonical pathways, Reactome subset | `53b9b506bf3be87700cbb3cbbbb7a6faa847fbe62e65421541b14a2b763bab6b` |
| `$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth` | CNN initialization (torchvision `ResNet18_Weights.IMAGENET1K_V1`, torchvision 0.20.1); downloaded automatically or from https://download.pytorch.org/models/resnet18-f37072fd.pth | He et al., CVPR 2016; torchvision | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |

The CNN (`rmap.CNNNet`) requests the torchvision ResNet-18 ImageNet weights at first use; torchvision downloads them to
its cache (`$TORCH_HOME/hub/checkpoints/`, by default `~/.cache/torch/hub/checkpoints/`), or the file can be placed there
beforehand.

The raw downloads used by the preparation scripts and their intermediate files (e.g. the log-normalized MacParland matrices
read by `exp/prep_liver.py` from `pkg/data/MacParland/`) are not redistributed; the caches above are derived from them, and
the preparation scripts document each step. The caches and the external files are sufficient for every run of the paper.
