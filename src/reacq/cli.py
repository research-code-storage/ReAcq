"""Command line: reacq fit | annotate | simulate | panels"""
import argparse
import sys
import warnings


def _add_input(p, what):
    p.add_argument("--layer", help=f"layer of the {what} file with the raw counts (default: X)")
    p.add_argument("--library", help="obs column with the library sizes over all genes (default: row sums of the counts)")
    p.add_argument("--gene-column", help="var column with the gene names (default: the index of var)")


def _input(a):
    return dict(layer=a.layer, library=a.library, gene_column=a.gene_column)


def parser():
    ap = argparse.ArgumentParser(prog="reacq", description="Cell type annotation that is robust to differences in sequencing "
                                 "depth, gene capture and ambient RNA. Input files are .h5ad files with raw counts.")
    ap.add_argument("--version", action="store_true", help="show the version and exit")
    sub = ap.add_subparsers(dest="command")

    p = sub.add_parser("fit", help="train a classifier on a labeled reference")
    p.add_argument("reference", help="reference .h5ad file")
    p.add_argument("--labels", required=True, help="obs column with the cell types")
    p.add_argument("--panel", required=True, help='.json file {cell type: [marker genes]} (see "reacq panels" for those of the paper), .txt '
                   'file with one gene per line, or "auto" to select marker genes from the reference')
    p.add_argument("--out", required=True, help="file for the trained classifier, e.g. model.pt")
    p.add_argument("--model", default="mlp", choices=["mlp", "linear", "gst", "vit", "cnn"], help="model type (default: mlp)")
    p.add_argument("--gene-sets", help="GMT file with the gene sets (gst only)")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--device", choices=["cuda", "cpu"], help="default: cuda if available")
    _add_input(p, "reference")

    p = sub.add_parser("annotate", help="annotate the cells of an unlabeled query")
    p.add_argument("model", help="file written by reacq fit")
    p.add_argument("query", help="query .h5ad file; annotate data of different protocols separately")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--no-match", action="store_true", help="use the trained classifier without adaptation (no ReAcq-Match)")
    p.add_argument("--samples", help="obs column with samples or donors: also writes the cell type proportions of each")
    p.add_argument("--h5ad", action="store_true", help="also write a copy of the query with the predicted cell types in obs")
    p.add_argument("--device", choices=["cuda", "cpu"], help="default: cuda if available")
    _add_input(p, "query")

    p = sub.add_parser("simulate", help="re-acquire cells with AcqSim at another depth, gene capture and ambient RNA level")
    p.add_argument("input", help=".h5ad file")
    p.add_argument("--out", required=True, help="output .h5ad file")
    p.add_argument("--depth", type=float, default=1.0, help="relative depth between 0 and 1 (default: 1)")
    p.add_argument("--capture-sd", type=float, default=0.0, help="SD of the log gene capture, drawn per gene (default: 0)")
    p.add_argument("--ambient", type=float, default=0.0, help="ambient RNA level (default: 0)")
    p.add_argument("--seed", type=int, default=0)
    _add_input(p, "input")

    p = sub.add_parser("panels", help="create the panels of the paper from the scMapNet marker database")
    p.add_argument("folder", nargs="?", help="folder with the two downloaded files; without it, the download links are shown")
    p.add_argument("--out", default="panels", help="output folder (default: panels)")
    return ap


def _fit(a):
    import anndata as ad
    from .api import ReAcq
    model = ReAcq(a.panel, model=a.model, gene_sets=a.gene_sets, device=a.device, seed=a.seed)
    ref = ad.read_h5ad(a.reference)
    print(f"training {a.model} on {ref.n_obs} cells ({model.device})", flush=True)
    model.fit(ref, a.labels, **_input(a)).save(a.out)
    print(f"{len(model.cell_types)} cell types, {len(model.genes)} genes -> {a.out}")


def _annotate(a):
    import anndata as ad
    from .api import ReAcq
    from .data import obs_values
    model = ReAcq.load(a.model, device=a.device)
    query = ad.read_h5ad(a.query)
    samples = None if a.samples is None else obs_values(query, a.samples, "samples")
    print(f"annotating {query.n_obs} cells ({model.device})", flush=True)
    result = (model.predict if a.no_match else model.annotate)(query, **_input(a))
    result.write(a.out, samples)
    if a.h5ad:
        from pathlib import Path
        query.obs["reacq_cell_type"] = result.labels.astype(str)
        query.obs["reacq_confidence"] = result.confidence
        query.write_h5ad(Path(a.out) / "query_annotated.h5ad")
    if result.shift is not None:
        s = result.shift.summary()
        print(f"library size ratio {s['library_size_ratio']:.2f}, SD of the log gene capture {s['capture_sd']:.2f}, "
              f"excess ambient RNA level {s['excess_ambient']:.3f}")
    for t, n in result.to_frame().cell_type.value_counts().items():
        print(f"{n:8d}  {t}")
    print(f"-> {a.out}")


def _simulate(a):
    import anndata as ad
    import numpy as np
    from .acqsim import simulate
    from .data import read_counts
    data = ad.read_h5ad(a.input)
    x, _, lib, _ = read_counts(data, None, a.layer, a.library, a.gene_column, "input")
    z = np.random.default_rng(a.seed + 1).normal(0, a.capture_sd, x.shape[1]) if a.capture_sd > 0 else None
    z = None if z is None else z - np.median(z)
    y, lib_new = simulate(x, depth=a.depth, log_capture=z, ambient=a.ambient, library=lib, seed=a.seed)
    out = ad.AnnData(y, obs=data.obs.copy(), var=data.var.copy())
    out.obs["library_size"] = lib_new
    if z is not None:
        out.var["log_capture"] = z
    out.write_h5ad(a.out)
    print(f"median library size {np.median(lib):.0f} -> {np.median(lib_new):.0f}; library sizes in obs['library_size'] -> {a.out}")


def _panels(a):
    import json
    from pathlib import Path
    from .panel import SCMAPNET, SCMAPNET_FILES, build_panels
    if a.folder is None:
        print("The panels of the paper consist of marker genes of the scMapNet marker database (Yu et al., J Adv Res 2026), which its\n"
              "authors provide under the license CC BY-NC 4.0. Download these two files into one folder:\n")
        print("\n".join(f"  {SCMAPNET}{name}" for name in SCMAPNET_FILES))
        print("\nThen run: reacq panels FOLDER")
        return
    out = Path(a.out)
    panels = build_panels(a.folder)
    out.mkdir(parents=True, exist_ok=True)
    for name, markers in panels.items():
        (out / f"{name}.json").write_text(json.dumps(markers, indent=1), encoding="utf8")
        print(f"{out / name}.json: {len(set().union(*markers.values()))} genes; markers of {', '.join(markers)}")


def main(argv=None):
    ap = parser()
    a = ap.parse_args(argv)
    if a.version:
        from . import __version__
        print(__version__)
        return 0
    if a.command is None:
        ap.print_help()
        return 2
    warnings.showwarning = lambda message, category, *rest, **kw: print(f"warning: {message}", file=sys.stderr)
    try:
        dict(fit=_fit, annotate=_annotate, simulate=_simulate, panels=_panels)[a.command](a)
    except (ValueError, KeyError, OSError, ImportError) as e:
        print(f"error: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
