"""CPU smoke: the REAL training path (tokenize, split, the training loop, checkpoints, tm_track) on a tiny generated
dataset with a tiny random-weight scGPT checkpoint (the real base checkpoints are 150-210 MB each), then the REAL
predictor on the artifact the platform would register, then the conformance checker.

What is stubbed: only the pretrained weights (random, a 2-layer d_model-32 model). Everything else is the code that
runs on the platform.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scgpt")
pytest.importorskip("anndata")
pytest.importorskip("scanpy")

import fixtures  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    fixtures.write_checkpoint(weights)
    counts = fixtures.write_counts(tmp_path / "counts.h5ad")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fixtures.env(monkeypatch, weights, run_dir, counts, epochs=3, batchSize=16, validationFraction=0.25)
    monkeypatch.chdir(ROOT)
    return {"weights": weights, "counts": counts, "run": run_dir, "tmp": tmp_path}


def _records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _registered_dir(run_dir):
    """The directory the worker registers: the best tm.checkpoint by the objective (val/loss, min) that holds a file."""
    records = _records(run_dir / "checkpoints.jsonl")
    best = min(records, key=lambda r: r["metrics"]["val/loss"])
    return Path(best["path"]) if Path(best["path"]).is_absolute() else run_dir / best["path"]


def test_training_run_reports_what_the_platform_reads(workspace):
    import train

    train.main()
    run = workspace["run"]
    steps = [r for r in _records(run / "metrics.jsonl") if "step" in r]
    assert {"train/loss", "val/loss", "val/accuracy", "val/macro_f1"} <= {k for r in steps for k in r}
    datasets = {r["role"]: r for r in _records(run / "datasets.jsonl")}
    assert set(datasets) == {"train", "validation"} and datasets["validation"]["rows"] > 0
    out = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run), "--objective", "val/loss:min",
         "--require-file", "tamarind_classifier.json", "--require-file", "best_model.pt",
         "--require-file", "args.json", "--require-file", "vocab.json", "--source", "train.py"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_predictor_serves_the_registered_artifact(workspace):
    import train

    train.main()
    run, tmp = workspace["run"], workspace["tmp"]
    artifact = _registered_dir(run)
    meta = json.loads((artifact / "tamarind_classifier.json").read_text())
    assert meta["classes"] == ["alpha", "beta", "gamma"] and meta["base_model"] == "blood"
    predictions = tmp / "predictions.csv"
    done = subprocess.run(
        [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "train.py:ScgptClassifier",
         "--weights", str(artifact), "--input", f"countsFile={workspace['counts']}", "--out", str(predictions)],
        capture_output=True, text=True, cwd=ROOT,
        env={**__import__("os").environ, "SCGPT_WEIGHTS": str(workspace["weights"]), "TAMARIND_RUN_DIR": str(tmp / "predict-run"),
             "TAMARIND_PREDICTIONS_FILE": str(predictions)},
    )
    assert done.returncode == 0, done.stdout + done.stderr
    check = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run), "--objective", "val/loss:min", "--predictions", str(predictions),
         "--columns", "cell_id,scgpt_label,scgpt_label_score", "--source", "train.py"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    import pandas as pd

    rows = pd.read_csv(predictions)
    assert len(rows) == 117 and set(rows["scgpt_label"]) <= set(meta["classes"])  # the 3 empty cells are dropped, as built-in
    assert rows["scgpt_label_score"].between(0, 1).all() and {"umap_1", "umap_2"} <= set(rows.columns)
    for name in ("results.h5ad", "embeddings.npy", "cells.csv", "summary.json"):
        assert (predictions.parent / name).is_file(), name
    assert np.load(predictions.parent / "embeddings.npy").shape == (117, 32)


def test_input_errors_leave_with_the_marker_and_exit_2(workspace, monkeypatch, capsys):
    import train

    monkeypatch.setenv("labelColumn", "no_such_column")
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 2
    assert "TamarindInputError: " in capsys.readouterr().err
