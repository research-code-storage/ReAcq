import json
import os

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from conftest import PANEL, make_cells
from scipy import sparse

from reacq import ReAcq, build_panels, load_panel, select_markers, simulate
from reacq.cli import main

pytestmark = pytest.mark.filterwarnings("ignore:.*library sizes were computed from only")


def accuracy(result, data):
    return float(np.mean(result.labels == data.obs.cell_type.to_numpy()))


def correlation(a, b):
    return float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std()))


# ------------------------------------------------------------------------------------------------ AcqSim
def test_simulate_depth_capture_and_ambient():
    k = np.full((4000, 5), 40)
    f = np.log([1, 0.5, 2, 1, 1])
    y, L = simulate(k, depth=0.5, log_capture=f, ambient=0.1, profile=[0, 0, 0, 0, 1], seed=1)
    m = np.asarray(y.mean(0)).ravel()
    before = 20 + 10 + 40 + 20 + 20
    np.testing.assert_allclose(m, [20, 10, 40, 20, 20 + 0.1 * before], rtol=0.02)
    np.testing.assert_allclose(L, np.asarray(y.sum(1)).ravel())


def test_simulate_without_gain_never_adds_counts():
    k = np.random.default_rng(0).poisson(5, (200, 30))
    y, _ = simulate(k, log_capture=np.full(30, 1.0), gain=False)
    assert (y.toarray() == k).all()
    y, _ = simulate(k, log_capture=np.full(30, 1.0), gain=True)
    assert y.sum() > 2 * k.sum()


def test_simulate_keeps_track_of_genes_outside_the_panel():
    k = np.full((3000, 4), 10)
    y, L = simulate(k, depth=0.25, library=np.full(3000, 1000.0), seed=3)
    assert abs(L.mean() - 250) < 2
    assert abs(y.sum(1).mean() - 10) < 0.3


@pytest.mark.parametrize("bad", [dict(depth=0), dict(depth=1.5), dict(ambient=-1), dict(log_capture=[0.0]), dict(library=[1.0])])
def test_simulate_rejects_invalid_parameters(bad):
    with pytest.raises(ValueError):
        simulate(np.full((3, 4), 2), **bad)


# ------------------------------------------------------------------------------------------------ annotation
def test_annotation_of_a_shifted_query(model):
    rng = np.random.default_rng(5)
    capture = rng.normal(0, 0.6, 300)
    q = make_cells(600, 2, depth=0.2, capture=capture, ambient=0.05)
    r = model.annotate(q)
    assert accuracy(r, q) > 0.95
    assert list(r.cells) == list(q.obs_names)
    np.testing.assert_allclose(r.probabilities.sum(1), 1, atol=1e-5)
    # The estimates recover the simulated shift. For the marker genes G000 to G059, the log ratios differ between the cell types
    # that express the gene and those that do not, so the pooling shrinks them by design; the other genes are compared.
    g = r.shift.genes.loc[[x for x in r.shift.genes.index if x >= "G060"]]
    truth = pd.Series(capture, index=q.var_names)[g.index]
    assert correlation(g.log_capture.to_numpy(), truth.to_numpy()) > 0.9
    assert 0.1 < r.shift.library_size_ratio < 0.4
    assert r.shift.ambient > 0.01
    assert r.shift.types_capture == 3


def test_adaptation_leaves_the_classifier_unchanged(model):
    q = make_cells(300, 3, depth=0.3)
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    p0 = model.predict(q)
    r = model.annotate(q)
    assert all(torch.equal(v, before[k]) for k, v in model.net.state_dict().items())
    assert (r.labels_before == p0.labels).all()
    assert (model.predict(q).probabilities.to_numpy() == p0.probabilities.to_numpy()).all()


def test_same_seed_same_result_and_untouched_random_state(reference, model):
    torch.manual_seed(1)
    state = torch.get_rng_state()
    again = ReAcq(PANEL, device="cpu", steps=150, match_steps=100).fit(reference, "cell_type")
    q = make_cells(300, 4, depth=0.3)
    a, b = again.annotate(q), model.annotate(q)
    assert (a.probabilities.to_numpy() == b.probabilities.to_numpy()).all()
    assert torch.equal(state, torch.get_rng_state())


def test_query_labels_are_never_read(model):
    q = make_cells(200, 6, depth=0.3)
    a = model.annotate(q)
    del q.obs["cell_type"]
    assert (model.annotate(q).labels == a.labels).all()


def test_gene_order_missing_genes_and_duplicates(model):
    q = make_cells(200, 7)
    a = model.predict(q)
    order = np.random.default_rng(0).permutation(q.n_vars)
    assert (model.predict(q[:, order]).labels == a.labels).all()
    # a gene split into two columns with the same name gives the same counts
    x = q.X.toarray()
    half = np.floor(x[:, :1] / 2)
    split = np.hstack([half, x[:, :1] - half, x[:, 1:]])
    names = [q.var_names[0]] + list(q.var_names)
    b = model.predict(split, genes=names, library=x.sum(1))
    np.testing.assert_allclose(b.probabilities.to_numpy(), a.probabilities.to_numpy(), atol=1e-6)
    # a missing gene is reported as missing
    with pytest.warns(UserWarning, match="1 of the 180 panel genes"):
        s = model.estimate_shift(q[:, 1:])
    assert np.isnan(s.genes.log_capture["G000"]) and s.genes.log_capture.notna().sum() == 179


def test_library_layer_and_data_frame_input(model):
    q = make_cells(200, 8)
    a = model.predict(q)
    h = q.copy()
    h.layers["counts"] = h.X.copy()
    h.X = sparse.csr_matrix(np.log1p(h.X.toarray()))
    with pytest.raises(ValueError, match="raw counts"):
        model.predict(h)
    assert (model.predict(h, layer="counts").labels == a.labels).all()
    assert (model.predict(q.to_df()).labels == a.labels).all()
    h.obs["total"] = np.asarray(q.X.sum(1)).ravel()
    panel_only = h[:, list(model.genes)].copy()
    b = model.predict(panel_only, layer="counts", library="total")
    np.testing.assert_allclose(b.probabilities.to_numpy(), a.probabilities.to_numpy(), atol=1e-6)


def test_warns_when_the_estimate_is_unreliable(model):
    with pytest.warns(UserWarning, match="unreliable"):
        model.annotate(make_cells(10, 9))


def test_wrong_gene_names_and_empty_cells(model):
    q = make_cells(20, 10)
    q.var_names = [f"ENSG{i}" for i in range(q.n_vars)]
    with pytest.raises(ValueError, match="only 0 of the 180 panel genes"):
        model.predict(q)
    with pytest.raises(ValueError, match="1 cells have no counts"):
        model.predict(np.vstack([np.zeros(180), np.ones(180)]), genes=model.genes)


# ------------------------------------------------------------------------------------------------ models and files
def custom(n_genes, n_types):
    return torch.nn.Sequential(torch.nn.Linear(n_genes, 16), torch.nn.ReLU(), torch.nn.Linear(16, n_types))


@pytest.mark.parametrize("name", ["linear", "gst", "vit", "custom"])
def test_other_models_and_saving(reference, tmp_path, name):
    extra = dict(steps=300 if name == "linear" else 60, match_steps=30)
    if name == "gst":
        sets = tmp_path / "sets.gmt"
        sets.write_text("\n".join("\t".join([f"S{i}", "x", *[f"G{j:03d}" for j in range(5 * i, 5 * i + 10)]]) for i in range(20)))
        extra["gene_sets"] = sets
    if name == "vit":
        extra.update(steps=15, match_steps=6, pretrain_steps=5, batch_size=32)
    m = ReAcq(PANEL, model=custom if name == "custom" else name, device="cpu", **extra).fit(reference, "cell_type")
    assert m.settings.training == ("standard" if name == "linear" else "reacq-rand")
    q = make_cells(150, 11, depth=0.5)
    a = m.annotate(q)
    assert accuracy(a, q) > 0.9
    m.save(tmp_path / "m.pt")
    b = ReAcq.load(tmp_path / "m.pt", device="cpu", **(dict(model=custom) if name == "custom" else {})).annotate(q)
    assert (a.probabilities.to_numpy() == b.probabilities.to_numpy()).all()
    pd.testing.assert_frame_equal(a.shift.genes, b.shift.genes)


def test_cnn_network():
    pytest.importorskip("torchvision")
    from reacq.networks import build
    genes, markers = load_panel(PANEL)
    net = build("cnn", genes, 3, markers, pretrained=False).eval()
    assert net(torch.ones(2, len(genes)), torch.full((2,), 1000.0)).shape == (2, 3)


def test_panels(tmp_path):
    (tmp_path / "p.txt").write_text("B\nA\n\nB\n")
    assert load_panel(tmp_path / "p.txt") == (["B", "A"], None)
    (tmp_path / "p.json").write_text(json.dumps({"x": ["B", "A"], "y": ["C"]}))
    assert load_panel(str(tmp_path / "p.json")) == (["A", "B", "C"], {"x": ["A", "B"], "y": ["C"]})
    with pytest.raises(ValueError, match="does not exist"):
        load_panel("liver")


def test_panels_of_the_paper_need_the_scmapnet_files(tmp_path, capsys):
    assert main(["panels"]) == 0
    assert "marker_location.csv" in capsys.readouterr().out
    with pytest.raises(ValueError, match="marker_location.csv does not exist"):
        build_panels(tmp_path)
    (tmp_path / "marker_location.csv").write_text("organ,cell type,id,Location\n")
    with pytest.raises(ValueError, match="not the version used in the paper"):
        build_panels(tmp_path)


@pytest.mark.skipif("SCMAPNET" not in os.environ, reason="SCMAPNET (folder with the two scMapNet files) is not set")
def test_panels_of_the_paper(tmp_path):
    assert main(["panels", os.environ["SCMAPNET"], "--out", str(tmp_path)]) == 0
    size = {p.stem: len(load_panel(p)[0]) for p in tmp_path.glob("*.json")}
    assert size == dict(liver=1970, lung=1393, pancreas=1064, pbmc=805)


def test_select_markers(reference):
    markers = select_markers(reference, "cell_type", 20)
    for t in PANEL:
        assert markers[t] == PANEL[t][:20]


def test_invalid_settings():
    with pytest.raises(TypeError, match="unknown setting"):
        ReAcq("auto", step=3)
    with pytest.raises(ValueError):
        ReAcq("auto", model="svm")
    with pytest.raises(ValueError):
        ReAcq("auto", training="none")
    with pytest.raises(ValueError, match="gene_sets"):
        ReAcq("auto", model="gst")
    with pytest.raises(ValueError, match="marker genes of each cell type"):
        ReAcq(["G000", "G001", "G002"], model="vit", device="cpu").fit(make_cells(30, 1), "cell_type")


# ------------------------------------------------------------------------------------------------ command line
def test_command_line(reference, tmp_path, capsys):
    reference.write_h5ad(tmp_path / "ref.h5ad")
    (tmp_path / "panel.json").write_text(json.dumps(PANEL))
    q = make_cells(200, 12)
    q.write_h5ad(tmp_path / "q0.h5ad")
    run = lambda *a: main([str(x) for x in a])
    assert run("simulate", tmp_path / "q0.h5ad", "--depth", 0.25, "--capture-sd", 0.3, "--ambient", 0.02, "--out", tmp_path / "q.h5ad") == 0
    assert run("fit", tmp_path / "ref.h5ad", "--labels", "cell_type", "--panel", tmp_path / "panel.json", "--device", "cpu",
               "--out", tmp_path / "m" / "model.pt") == 0
    out = tmp_path / "out"
    assert run("annotate", tmp_path / "m" / "model.pt", tmp_path / "q.h5ad", "--samples", "donor", "--h5ad", "--device", "cpu", "--out", out) == 0
    assert "library size ratio" in capsys.readouterr().out
    table = pd.read_csv(out / "annotation.csv", index_col=0)
    assert np.mean(table.cell_type.to_numpy() == q.obs.cell_type.to_numpy()) > 0.95
    share = pd.read_csv(out / "proportions.csv", index_col=0)
    np.testing.assert_allclose(share.sum(1), 1)
    assert json.loads((out / "shift.json").read_text())["library_size_ratio"] < 0.4
    assert "reacq_cell_type" in ad.read_h5ad(out / "query_annotated.h5ad").obs
    assert run("annotate", tmp_path / "m" / "model.pt", tmp_path / "missing.h5ad", "--out", out) == 1
    assert "error:" in capsys.readouterr().err
