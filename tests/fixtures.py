"""Fixtures built in code (no data file is committed): a tiny random-weight scGPT checkpoint, a gene table and a small
labelled count matrix whose three cell types differ in which genes are high."""

import json
import os
from pathlib import Path

import numpy as np

N_GENES = 640
SPECIAL = ["<pad>", "<cls>", "<eoc>"]
ARGS = {
    "pad_token": "<pad>", "pad_value": -2, "n_bins": 51, "embsize": 32, "nheads": 2, "d_hid": 32, "nlayers": 2,
    "n_layers_cls": 3, "dropout": 0.2, "max_seq_len": 1200,
}


def gene_symbols():
    return [f"GENE{i:04d}" for i in range(N_GENES)]


def ensembl_ids():
    return [f"ENSG{i + 1:011d}" for i in range(N_GENES)]


def write_checkpoint(weights_dir, folder="scGPT_blood"):
    """weights_dir/<folder>/{args.json, vocab.json, best_model.pt} with random weights, plus weights_dir/gene_symbols.tsv."""
    import torch

    from scgpt_tool import core

    root = Path(weights_dir)
    (root / folder).mkdir(parents=True, exist_ok=True)
    vocab = {g: i for i, g in enumerate(SPECIAL + gene_symbols())}
    (root / folder / "vocab.json").write_text(json.dumps(vocab))
    args = dict(ARGS, ntoken=len(vocab))
    (root / folder / "args.json").write_text(json.dumps(args))
    torch.manual_seed(123)
    # embed_data's shape for a checkpoint: the MVC decoder it carries and a one-class head.
    model = core.build_model(args, vocab, n_cls=1, do_mvc=True)
    torch.save(model.state_dict(), root / folder / "best_model.pt")
    rows = ["ensembl_id\tsymbol"] + [f"{e}\t{s}" for e, s in zip(ensembl_ids(), gene_symbols())]
    (root / "gene_symbols.tsv").write_text("\n".join(rows) + "\n")
    return root / folder


def write_counts(path, n_cells=120, seed=0, ensembl=False, labelled=True):
    """An .h5ad of raw integer counts: 3 cell types, each with its own block of high genes; 3 cells are empty."""
    import anndata
    import pandas as pd
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    genes = ensembl_ids() if ensembl else gene_symbols()
    types = np.array(["alpha", "beta", "gamma"])[np.arange(n_cells) % 3]
    base = rng.poisson(0.4, size=(n_cells, N_GENES))
    block = N_GENES // 3
    for k, t in enumerate(["alpha", "beta", "gamma"]):
        base[np.ix_(types == t, np.arange(k * block, (k + 1) * block))] += rng.poisson(4, size=((types == t).sum(), block))
    base[:3] = 0
    obs = pd.DataFrame(index=[f"cell{i}" for i in range(n_cells)])
    if labelled:
        obs["cell_type"] = types
    adata = anndata.AnnData(X=sp.csr_matrix(base.astype(np.float32)), obs=obs, var=pd.DataFrame(index=genes))
    adata.write_h5ad(path)
    return str(path)


def env(monkeypatch, weights_dir, run_dir, counts, **extra):
    from scgpt_tool import core

    monkeypatch.setattr(core, "WEIGHTS_DIR", str(weights_dir))
    monkeypatch.setenv("SCGPT_WEIGHTS", str(weights_dir))
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(run_dir))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", "")
    monkeypatch.setenv("countsFile", str(counts))
    monkeypatch.setenv("labelColumn", "cell_type")
    monkeypatch.setenv("baseCheckpoint", "blood")
    for key, value in extra.items():
        monkeypatch.setenv(key, str(value))
    os.environ.pop("TAMARIND_MODE", None)
