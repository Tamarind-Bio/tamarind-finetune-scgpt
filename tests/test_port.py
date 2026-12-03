"""The ported helpers against the built-in's behaviour: seeded tokenization (the reproducibility contract of the
predictor), the label checks and the split, and the settings checks."""

import hashlib

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("anndata")
pytest.importorskip("scgpt")

import anndata  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from scgpt_tool import core  # noqa: E402
from scgpt_tool import singlecell_io as scio  # noqa: E402

# sha256 of every cell's token ids and binned values from tamarind-utils run_scgpt.py:tokenize @ 902329d6 on the matrix
# below with np.random.default_rng(0) and max_len 21 (cells with more than 20 detected genes are subsampled).
BUILTIN_TOKENIZE_DIGEST = "ffb4001bd7af41ccec96c143148230c91a5a3124d12c93db7d4cee8303b5f2fe"


def _matrix():
    x = np.random.default_rng(5).poisson(1.2, size=(12, 40)).astype(np.float32)
    x[3] = 0
    return anndata.AnnData(X=sp.csr_matrix(x), var=pd.DataFrame(index=[f"G{i}" for i in range(40)]))


def _vocab():
    return {"<pad>": 0, "<cls>": 1, "<eoc>": 2, **{f"G{i}": 3 + i for i in range(40)}}


def _digest(cells):
    h = hashlib.sha256()
    for ids, values in cells:
        h.update(ids.tobytes())
        h.update(values.tobytes())
    return h.hexdigest()


def test_tokenize_reproduces_the_builtin_bins_and_subsampling():
    cells, detected = core.tokenize(_matrix(), _vocab(), 21, 0, np.random.default_rng(0))
    assert _digest(cells) == BUILTIN_TOKENIZE_DIGEST
    assert detected[3] == 0 and len(cells[3][0]) == 0  # an empty cell stays empty, and uses no random numbers


def test_binning_depends_on_the_cell_order_so_the_seed_is_part_of_the_contract():
    adata = _matrix()
    reversed_cells, _ = core.tokenize(adata[::-1].copy(), _vocab(), 21, 0, np.random.default_rng(0))
    assert _digest(reversed_cells[::-1]) != BUILTIN_TOKENIZE_DIGEST


def test_check_labels_refuses_what_the_built_in_refuses():
    ok = pd.Series(["a"] * 6 + ["b"] * 6)
    assert core.check_labels(ok, "ct") == ["a", "b"]
    with pytest.raises(scio.InputError, match="at least 2 cell types"):
        core.check_labels(pd.Series(["a"] * 9), "ct")
    with pytest.raises(scio.InputError, match="at least 5 labelled cells"):
        core.check_labels(pd.Series(["a"] * 9 + ["b"] * 2), "ct")


def test_split_holds_out_every_class_and_caps_training():
    labels = pd.Series(["a"] * 40 + ["b"] * 40 + ["c"] * 8 + [None] * 5)
    train, valid = core.split_labels(labels, 0.25, 1000)
    assert not set(train) & set(valid) and len(valid) == 10 + 10 + 2
    assert {labels.iloc[i] for i in valid} == {"a", "b", "c"} and {labels.iloc[i] for i in train} == {"a", "b", "c"}
    capped, _ = core.split_labels(labels, 0.25, 30)
    assert len(capped) == 30 and {labels.iloc[i] for i in capped} == {"a", "b", "c"}
    assert all(np.array_equal(a, b) for a, b in zip(core.split_labels(labels, 0.25, 30), (capped, _)))  # seeded


def test_settings_are_checked_like_the_built_in_form():
    good = {"epochs": 10, "learningRate": 1e-4, "batchSize": 32, "validationFraction": 0.1, "maxTrainingCells": 100000,
            "freezeEncoder": False}
    assert core.check_settings(good) == good
    for key, bad in (("epochs", 0), ("epochs", 2.5), ("batchSize", 65), ("learningRate", 1e-2), ("validationFraction", 0.6),
                     ("maxTrainingCells", 10)):
        with pytest.raises(scio.InputError):
            core.check_settings({**good, key: bad})


def test_training_takes_only_h5ad(tmp_path):
    (tmp_path / "x.h5").write_bytes(b"x")
    with pytest.raises(scio.InputError, match="only an AnnData"):
        core.resolve_input_file(str(tmp_path / "x.h5"), "countsFile", core.TRAIN_EXTENSIONS)
    assert core.resolve_input_file(str(tmp_path / "x.h5"), "countsFile", core.PREDICT_EXTENSIONS).endswith("x.h5")
