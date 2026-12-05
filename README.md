# scGPT Cell Type Classifier (fine-tune)

Fine-tune [scGPT](https://github.com/bowang-lab/scGPT) to classify the cell types of your own labelled single-cell
RNA-seq data on Tamarind, watch the loss curves live, compare runs in Experiments, and use the trained model to label new
count matrices. Open source; fork it to change the training.

## What it trains

A cell-type classifier on top of a pretrained scGPT checkpoint, following upstream's annotation tutorial: each cell becomes
its detected genes (up to 3,000) with each count replaced by its quantile bin (1-50) among that cell's non-zero counts,
the `<cls>` output feeds a 3-layer classification head, and the whole model is trained with Adam (learning rate decayed by
0.9 each epoch), fp16 autocast on a GPU and gradient clipping at 1. The epoch with the lowest validation loss is the model.

You supply:

- **Count Matrix** (`countsFile`): an `.h5ad` file of raw counts from **human** cells, with each cell's type in the cell
  table (`obs`). Up to 5 GB and 200,000 cells. Raw integer counts are found in `layers[countsLayer]`, `X`,
  `layers["counts"]` or `.raw`, in that order. Genes are read as symbols or Ensembl IDs (`geneColumn` names a `var`
  column; otherwise the gene names are used); at least 500 must be in scGPT's vocabulary.
- **Cell Type Column** (`labelColumn`): the `obs` column with each cell's type. Cells with no value are left out. You need
  2 to 500 types with at least 5 cells each.
- **Pretrained Model** (`baseCheckpoint`): `whole-human` (default), `continual-pretrained`, `blood`, `brain`, `heart`,
  `lung`, `kidney` or `pan-cancer`.
- Optional `geneColumn` and `countsLayer`.

## Settings (hyperparameters)

| Setting | Type | Default | Range | Meaning |
|---|---|---|---|---|
| `epochs` | int | 10 | 1-30 | Passes over the training cells |
| `learningRate` | float | 1e-4 | 1e-6 to 1e-3 | Adam learning rate |
| `batchSize` | int | 32 | 4-64 | Cells per step |
| `validationFraction` | float | 0.1 | 0.05-0.5 | Share of each cell type held out for validation |
| `maxTrainingCells` | int | 100000 | 1000-200000 | Training cells sampled when more remain |
| `freezeEncoder` | bool | false | | Keep the gene and value embeddings fixed |

**Do not sweep `validationFraction`.** It chooses which cells are validated (the split uses a fixed seed), so runs that differ in
it are scored on different cells and their scores are not comparable. `maxTrainingCells` only thins the training cells: the
validation cells are drawn first and do not change with it, so it can be swept (the cap keeps each cell type's share, at least
one cell of every type, as in the built-in tool). (`tm.log_dataset` records both sets, each cell by its id, its label and a digest of its tokens, so two files that reuse cell ids are
different sets; Experiments ranks only runs that report the same validation set.) The platform makes every numeric setting sweepable and cannot be told otherwise.

A default run (10 epochs, 100,000 cells) is about 15 hours on an L40S, inside the 24 h limit. As in the built-in tool, a
job whose training cells x epochs exceed 2,000,000 is refused with a message.

## What it reports

- Live: `train/loss` (per batch, thinned to at most ~2,000 points), `train/lr`, `train/epoch_loss`, `val/loss`,
  `val/accuracy`, `val/macro_f1`, `val/weighted_f1`, `epoch`. Validation runs once per epoch.
- Checkpoints: one whenever `val/loss` improves (the built-in tool keeps the same epoch). The best by `val/loss` (min) is
  registered as the model; each checkpoint directory is the complete model (`best_model.pt`, `args.json`, `vocab.json`,
  `tamarind_classifier.json` with the class order, base checkpoint, input length and best epoch).
- Final: the best epoch's validation metrics, logged at its step so the model card carries them, and as `final/*`.
- Datasets: `train` and `validation`, fingerprinted by cell id.

**There is no held-out test split.** The validation set chooses the epoch and is also the score, so the reported
accuracy and F1 are optimistic (same as the built-in tool).

## Serving the model

`@tm.predictor`: inputs `countsFile` (`.h5ad`, 10x `.h5` or zipped 10x folder), `geneColumn`, `countsLayer`; outputs
`predictions.csv` with one row per labelled cell: `cell_id`, `umap_1`, `umap_2`, `scgpt_label`, `scgpt_label_score`
(softmax confidence, 0-1). It also writes `results.h5ad` (your cells with the scGPT embedding, UMAP and labels),
`embeddings.npy`, `cells.csv` and `summary.json` into the job's output folder. Cells in which no gene is in scGPT's
vocabulary are dropped, as in the built-in tool. The labels are reproducible: the binning's random tie-breaking uses the
built-in tool's seed (0), consumed in file order.

Models trained by this tool only. Embeddings from a base scGPT checkpoint (no fine-tuning) stay on the built-in Tamarind
`scgpt` tool.

## Differences from the built-in Tamarind tool

Only what the platform forces or tracking needs:

- The built-in's `model` setting (the pretrained checkpoint) is called `baseCheckpoint` here: a tool with a predictor
  cannot have an input named `model`, `modelId`, `baseModel`, `trainingJob` or `task`.
- The best epoch is saved through `tm.checkpoint` as it happens, and the registered model is that checkpoint directory
  (the built-in kept the best weights in memory and wrote `model/` at the end). Same selection rule.
- The training job reports the best epoch's validation metrics. It does **not** rescore every cell afterwards, and writes no
  `results.h5ad`, `embeddings.npy`, `cells.csv`, viewer store, `metrics.json` or `history.json` for the training cells
  (it writes `training_summary.json`). Run the predictor on the same file to get those. The job-page single-cell viewer is
  keyed to built-in job types and is not available for either job.
- Added reporting only: validation macro and weighted F1 each epoch (from the argmax the validation pass already takes).
- The serving job writes `predictions.csv` (the SDK's file) as well as the built-in's `cells.csv`.
- `results.h5ad`, `embeddings.npy` and `summary.json` are written to the job's output folder but are **not declared as
  `producedOutputs`**: a hand-written `finetune.predictor.producedOutputs` that differs from the decorators fails the
  platform build (`FinetuneBlockStale`), and the decorator can only declare `predictions.csv`.
- Input errors print the built-in's `TamarindInputError:` message and exit 2.

## Build notes

The image installs the scGPT package from the same upstream source the built-in image ships (bowang-lab/scGPT
`cebd6fae655b9c585a4807daa3ac31bb764f06b4`: its `scgpt/` tree is identical to the one in Tamarind's built-in scgpt image), with the
built-in image's pins. `bake_weights.py` downloads the eight base checkpoints and the Ensembl-to-symbol gene table at build
time, verifies each file against `weights_manifest.json` (size and sha256), and writes them under `/opt/scgpt-weights`.
The build needs the network; the running tool does not. (`tamarind custom-tools validate` warns about the network call in
`bake_weights.py`; it is build-time only.)

## Upstream and licences

- Code: [bowang-lab/scGPT](https://github.com/bowang-lab/scGPT) @ `cebd6fae655b9c585a4807daa3ac31bb764f06b4`, **MIT**.
  The data-reading code in `scgpt_tool/` is Tamarind's own, vendored from `tamarind-utils` @ `902329d6` (file headers say
  which lines).
- Weights: the eight checkpoints upstream's README publishes on Google Drive. **No weights licence is stated** by the
  authors. The build downloads them from the Hugging Face mirrors `perturblab/scgpt-*` (pinned commits, third-party
  uploads whose model cards say MIT; that is the uploader's label, not the authors' statement). The mirror's `blood`
  checkpoint is byte-identical to the Drive file (sha256 `56e68896...eeb41`); the `continual-pretrained` file is also
  byte-identical to the one in `tdc/scGPT`. The other six were not compared with Drive. Origin folders are listed in
  `weights_manifest.json`. Do not treat the weights as redistributable under MIT until the authors say so.
- Gene table: built from `gene_info.csv`, the attachment upstream's README links (CELLxGENE census feature ids and names).

## Develop locally (CPU, no Docker)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
  -r requirements-ci.txt https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz
uv pip install --python .venv/bin/python --no-deps https://github.com/bowang-lab/scGPT/archive/cebd6fae655b9c585a4807daa3ac31bb764f06b4.tar.gz
.venv/bin/python -m pytest tests -q
```

The tests generate a tiny random-weight checkpoint and a small labelled matrix in code, train for a few epochs, serve the
artifact, and run `dev/check_conformance.py`. `dev/differential.py` trains the same input with the built-in's pinned
`run_scgpt.py` and compares epoch by epoch. `tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind
finetuning repos and identical in each.
