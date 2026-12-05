"""scGPT cell-type classifier: fine-tune on your own labelled cells, watch the curves, serve the model.

Port of the built-in scgpt-finetune (training) and scgpt-inference (serving) tools, tamarind-utils @ 902329d6f
(run_scripts/run_scgpt.py), reporting through tm_track. The algorithm, defaults and data preparation are the built-in's;
see README.md for the differences. Inputs arrive as environment variables (and /app/inputs/), hyperparameters through
tm.hyperparameters(). Decorator arguments are literals: the platform reads this file without importing it.
"""

import json
import os
import sys
from pathlib import Path

import tamarind as tm

import tm_track
from scgpt_tool import core
from scgpt_tool import singlecell_io as scio


@tm.training_run(
    gpu="L40S",          # the built-in's resources (resource-configs.prod.yaml scgpt-finetune): L40S, 48Gi, 4 cpu, 24 h
    memory="48Gi",
    cpu=4,
    timeout_hours=24,
    hyperparameters={
        # The form settings of the built-in scgpt-finetune (job_settings.js at the website pin): same names, defaults, bounds.
        "epochs": tm.Int(10, 1, 30, display_name="Training Epochs",
                         description="Number of passes over the training cells. The model kept is the epoch that did best on the held-out cells."),
        "learningRate": tm.Float(0.0001, 0.000001, 0.001, display_name="Learning Rate",
                                 description="Step size for training (Adam, decayed by 0.9 each epoch). The default suits most datasets."),
        "batchSize": tm.Int(32, 4, 64, display_name="Batch Size", description="Cells per training step."),
        "validationFraction": tm.Float(0.1, 0.05, 0.5, display_name="Share of cells held out for validation",
                                       description="Share of the labelled cells held back to measure accuracy. It changes which cells are validated: runs that differ in it are not comparable."),
        "maxTrainingCells": tm.Int(100000, 1000, 200000, display_name="Maximum Training Cells",
                                   description="When more labelled cells than this remain after the validation split, this many are sampled. It changes the training set, so runs that differ in it are not comparable."),
        "freezeEncoder": tm.Bool(False, display_name="Keep the gene embeddings fixed",
                                 description="Train the rest of the model but leave its learned gene and expression embeddings unchanged."),
    },
    objective=("val/loss", "min"),   # the built-in keeps the epoch with the lowest validation loss
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/loss"},
        {"type": "curve", "metric": "val/macro_f1"},
        {"type": "curve", "metric": "val/accuracy"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "distribution", "metric": "val/loss"},
        {"type": "distribution", "metric": "val/macro_f1"},
        {"type": "scatter", "metric": "val/loss", "x": "learningRate"},
        {"type": "scatter", "metric": "val/macro_f1", "x": "learningRate"},
    ],
)
def main():
    hp = tm.hyperparameters()
    try:
        result = core.train(
            counts_file=os.environ.get("countsFile", ""),
            label_column=core.column_name(os.environ.get("labelColumn"), "label column"),
            checkpoint=os.environ.get("baseCheckpoint") or core.DEFAULT_MODEL,
            gene_column=core.column_name(os.environ.get("geneColumn"), "gene column"),
            counts_layer=core.column_name(os.environ.get("countsLayer"), "counts layer"),
            hp=hp,
        )
    except scio.InputError as exc:
        scio.fail(exc)
    # The pretrained checkpoint this run started from, spelled as upstream's release folder does (scGPT_human,
    # scGPT_CP, ...), not as the form labels it.
    tm.base_model(result["checkpoint"])
    best = next(r for r in result["history"] if r["epoch"] == result["best_epoch"])
    # Final numbers at the best checkpoint's step, so the registered model carries them (step-less scores do not).
    tm_track.log_final(result["best_metrics"], result["best_step"])
    summary = {k: result[k] for k in ("best_epoch", "best_step", "classes", "train_cells", "validation_cells",
                                      "frozen_parameters", "train_seconds", "checkpoint", "history", "stats")}
    summary["best_validation"] = {"loss": best["valid_loss"], "accuracy": best["valid_accuracy"]}
    with open(tm.run_dir() / "training_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(json.dumps({"best_epoch": result["best_epoch"], "train_cells": result["train_cells"],
                      "validation_cells": result["validation_cells"], **result["best_metrics"]}), flush=True)


@tm.predictor(
    gpu="L4",            # scgpt-inference's resources: L4, 48Gi
    memory="48Gi",
    inputs=[
        {"name": "countsFile", "type": "file", "extension": ["h5ad", "h5", "zip"], "required": True, "displayName": "Count Matrix",
         "descr": "Single-cell RNA-seq counts from human cells: an .h5ad file, a 10x .h5 file, or a zipped 10x folder (matrix, barcodes and features files). Up to 5 GB and 200,000 cells."},
        {"name": "geneColumn", "type": "text", "required": False, "displayName": "Gene ID Column",
         "descr": "Name of the column in the gene table (var) that holds gene symbols or Ensembl IDs. Leave blank to use the gene names."},
        {"name": "countsLayer", "type": "text", "required": False, "displayName": "Counts Layer",
         "descr": "Name of the layer that holds raw counts. Leave blank to look in X, then in a layer named counts, then in .raw."},
    ],
    outputs={"cell_id": "string", "scgpt_label": "string", "scgpt_label_score": "number"},
)
class ScgptClassifier:
    """Labels every cell of a count matrix with the classifier this tool trained (the built-in scgpt-inference)."""

    def load(self, artifact_dir):
        self.classifier = core.Classifier()
        self.classifier.load(artifact_dir)

    def predict(self, inputs):
        # Non-file inputs arrive in inputs.json; fall back to the environment variable of the same name.
        def value(name):
            return inputs.get(name) or os.environ.get(name)

        predictions = os.environ.get("TAMARIND_PREDICTIONS_FILE")
        out_dir = Path(predictions).parent if predictions else tm.run_dir()
        # Beside predictions.csv: results.h5ad, embeddings.npy, cells.csv, summary.json (the built-in's files).
        return self.classifier.predict(value("countsFile"), value("geneColumn"), value("countsLayer"), out_dir=str(out_dir))


if __name__ == "__main__":
    sys.exit(main())
