"""scGPT (bowang-lab/scGPT) cell-type classifier: tokenization, model, labels and the training loop.

Source: tamarind-utils run_scripts/run_scgpt.py at 902329d6fde8543587ff656785029af3b68cfbf8 (Tamarind's own code),
ported from the built-in scgpt-finetune and scgpt-inference tools. Every definition from the pinned file that is
carried (43 of them: constants, vocabulary and tokenization, model and forward pass, seeding, label checks, split,
metrics, read_classifier) is verbatim except prepare() and train_classifier(). Changes, marked "tamarind-finetune:":
  * the embed mode (base-model embeddings) and EMBED_MAX_LEN are not carried: those stay on the built-in scgpt tool;
  * WEIGHTS_DIR and the checkpoint-folder lookup serve the baked base checkpoints (training only);
  * train_classifier reports through tm_track and saves a complete checkpoint when the validation loss improves;
  * run_finetune / run_inference are re-shaped as train() and the predictor (train.py) calling prepare/forward_cells.
The upstream scGPT package (MIT) is installed in the image from a pinned commit; this file imports it lazily.
"""
import copy
import json
import math
import os
import re
import shutil
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import singlecell_io as scio

TOOL = "scgpt"
# obsm["X_scgpt"], obs["scgpt_label"]: one key for every checkpoint; the checkpoint is in summary.json.
OUTPUT_KEY = "scgpt"
# tamarind-finetune: the baked checkpoints and gene_symbols.tsv live here (Dockerfile); same default as the built-in image.
WEIGHTS_DIR = os.environ.get("SCGPT_WEIGHTS", "/opt/scgpt-weights")
GENE_TABLE = "gene_symbols.tsv"

# The checkpoints offered (upstream's README list), keyed by the setting value. Each folder holds
# upstream's args.json, best_model.pt and vocab.json; all share one architecture.
MODELS = {
    "whole-human": {"dir": "scGPT_human"},
    "continual-pretrained": {"dir": "scGPT_CP"},
    "blood": {"dir": "scGPT_blood"},
    "brain": {"dir": "scGPT_brain"},
    "heart": {"dir": "scGPT_heart"},
    "lung": {"dir": "scGPT_lung"},
    "kidney": {"dir": "scGPT_kidney"},
    "pan-cancer": {"dir": "scGPT_pancancer"},
}
DEFAULT_MODEL = "whole-human"
SPECIAL_TOKENS = ("<pad>", "<cls>", "<eoc>")
N_BINS = 51
FINETUNE_MAX_LEN = 3001
# Rows per forward pass, halved on a CUDA out-of-memory error; batches are length-sorted, longest first.
EMBED_BATCH = 64
MIN_GENES = 500
MAX_CELLS = 200_000
# Loading keeps the uploaded matrix, a raw-counts copy and the gene-mapped copy at once; the
# tokenized cells add ~5 bytes per detected gene (int32 id, int8 bin).
MAX_INPUT_BYTES = 12 * 1024**3
MIN_CELLS_PER_CLASS = 5
MAX_CLASSES = 500
# Training cells x epochs. Measured ~38 training cells/s per epoch on an L40S (9k PBMCs, 3,001 tokens,
# batch 32), so this is ~15 h of training, inside the finetune's 24 h T2 timeout.
MAX_CELL_EPOCHS = 2_000_000
SEED = 0
CLASSIFIER_META = "tamarind_classifier.json"
MODEL_FILES = ("args.json", "best_model.pt", "vocab.json")
# The tutorial's model is built from these; a checkpoint's args.json overrides the shape keys.
FLASH_RENAMES = (
    (re.compile(r"self_attn\._impl\.Wqkv\."), "self_attn.in_proj_"),
    (re.compile(r"self_attn\.Wqkv\."), "self_attn.in_proj_"),
    (re.compile(r"self_attn\._impl\.out_proj\."), "self_attn.out_proj."),
)


def model_spec(name):
    if name not in MODELS:
        raise scio.InputError(f"Unknown scGPT model {name!r}. Choose one of {', '.join(MODELS)}.")
    spec = dict(MODELS[name])
    spec["name"] = name
    spec["path"] = os.path.join(WEIGHTS_DIR, spec["dir"])
    return spec


# ---------------------------------------------------------------------------------------------
# Vocabulary + tokenization
# ---------------------------------------------------------------------------------------------

def load_vocab(model_dir):
    """vocab.json (gene symbol or special token -> id), with the special tokens upstream appends."""
    with open(os.path.join(model_dir, "vocab.json")) as fh:
        vocab = {str(k): int(v) for k, v in json.load(fh).items()}
    for token in SPECIAL_TOKENS:
        if token not in vocab:
            vocab[token] = max(vocab.values()) + 1
    return vocab


def gene_vocab(vocab, gene_table):
    """The model's genes as the table map_genes reads.

    scGPT names genes by symbol only, so a symbol the gene table can place gets its Ensembl ID (and
    a file named by Ensembl ID can be read); a symbol it cannot place keeps itself as its ID, which
    no Ensembl ID matches, so it is still read from a file named by symbol.
    """
    symbols = [g for g in vocab if g not in SPECIAL_TOKENS]
    table = gene_table.dropna(subset=["ensembl_id", "symbol"]).astype(str)
    table = table.drop_duplicates("symbol").drop_duplicates("ensembl_id")
    to_id = dict(zip(table["symbol"], table["ensembl_id"]))
    return pd.DataFrame({"ensembl_id": [to_id.get(s, s) for s in symbols], "symbol": symbols})


def bin_values(values, n_bins, rng):
    """upstream scgpt.preprocess.binning of one cell's nonzero values: quantile bins 1..n_bins-1,
    a value sitting on several equal edges spread uniformly over them."""
    edges = np.quantile(values, np.linspace(0, 1, n_bins - 1))
    left = np.digitize(values, edges)
    right = np.digitize(values, edges, right=True)
    return np.ceil(rng.random(len(values)) * (right - left) + left).astype(np.int64)


def tokenize(adata, vocab, max_len, cls_value, rng, n_bins=N_BINS):
    """Every cell as (token ids, binned values), <cls> first. adata: counts, var_names = vocab symbols.

    Returns (list of (int32 ids, int8 values) per cell; per-cell count of detected model genes).
    A cell with no detected model gene gets empty arrays (the caller drops it).
    """
    gene_ids = np.array([vocab[g] for g in adata.var_names], dtype=np.int32)
    X = sp.csr_matrix(adata.X)
    cls_id = vocab["<cls>"]
    keep = max_len - 1
    cells, detected = [], np.zeros(X.shape[0], dtype=np.int64)
    for i in range(X.shape[0]):
        start, end = X.indptr[i], X.indptr[i + 1]
        cols, vals = X.indices[start:end], np.asarray(X.data[start:end], dtype=np.float64)
        nonzero = vals > 0
        cols, vals = cols[nonzero], vals[nonzero]
        detected[i] = len(cols)
        if not len(cols):
            cells.append((np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int8)))
            continue
        bins = bin_values(vals, n_bins, rng)
        if len(cols) > keep:
            pick = np.sort(rng.permutation(len(cols))[:keep])
            cols, bins = cols[pick], bins[pick]
        ids = np.concatenate(([cls_id], gene_ids[cols])).astype(np.int32)
        values = np.concatenate(([cls_value], bins)).astype(np.int8)
        cells.append((ids, values))
    return cells, detected


def read_gene_table():
    path = os.path.join(WEIGHTS_DIR, GENE_TABLE)
    if not os.path.isfile(path):
        return pd.DataFrame(columns=["ensembl_id", "symbol"])
    return pd.read_csv(path, sep="\t", dtype=str)


def prepare(job, model_dir, max_len, cls_value, rng, keep_original=True):
    """Read the staged file, map genes onto the model's vocabulary and tokenize.

    Returns (original AnnData restricted to the cells kept, tokenized cells, stats, their obs, vocab).

    tamarind-finetune: keep_original=False skips the copy of the uploaded matrix (training writes no results.h5ad),
    and the return value lists the vocab the built-in also returned. Nothing else differs from the built-in.
    """
    original, working = scio.load_job_input(job, max_cells=MAX_CELLS, max_bytes=MAX_INPUT_BYTES)
    if working.n_obs > MAX_CELLS:
        raise scio.InputError(f"The file has {working.n_obs:,} cells; scGPT jobs take at most {MAX_CELLS:,}.")
    vocab = load_vocab(model_dir)
    mapped, gene_stats = scio.map_genes(
        working, gene_vocab(vocab, read_gene_table()), target="symbol",
        gene_column=job.get("gene_column"), min_genes=MIN_GENES, species="human",
    )
    cells, detected = tokenize(mapped, vocab, max_len, cls_value, rng)
    kept = np.flatnonzero(detected > 0)
    if not len(kept):
        raise scio.InputError("No cell expresses any gene scGPT knows; check that the matrix holds counts per gene.")
    stats = dict(gene_stats)
    stats.update({
        "counts_source": working.uns.get("tamarind_counts_source", "X"),
        "cells_in_file": int(working.n_obs),
        "cells_without_model_genes": int(working.n_obs - len(kept)),
        "median_genes_per_cell": float(np.median(detected[kept])),
        "cells_subsampled": int(np.sum(detected[kept] > max_len - 1)),
        "max_genes_per_cell": int(max_len - 1),
    })
    # results.h5ad carries the cells as uploaded (all genes, feature-type filter undone); the
    # working copy's obs_names are the same cells in the same order.
    original = original[working.obs_names[kept]].copy() if keep_original else None
    return original, [cells[i] for i in kept], stats, working.obs.iloc[kept], vocab


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------

def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _autocast(device):
    """fp16 autocast on a GPU, as upstream runs both embedding and training."""
    import contextlib

    import torch

    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def read_args(model_dir):
    with open(os.path.join(model_dir, "args.json")) as fh:
        return json.load(fh)


def build_model(args, vocab, n_cls, do_mvc, dropout=None):
    """upstream TransformerModel on PyTorch attention, shaped by a checkpoint's args.json."""
    from scgpt.model import TransformerModel

    return TransformerModel(
        ntoken=len(vocab), d_model=args["embsize"], nhead=args["nheads"], d_hid=args["d_hid"],
        nlayers=args["nlayers"], nlayers_cls=args.get("n_layers_cls", 3), n_cls=n_cls, vocab=vocab,
        dropout=args["dropout"] if dropout is None else dropout, pad_token=args.get("pad_token", "<pad>"),
        pad_value=args.get("pad_value", -2), do_mvc=do_mvc, do_dab=False, use_batch_labels=False,
        domain_spec_batchnorm=False, input_emb_style="continuous", n_input_bins=N_BINS,
        cell_emb_style="cls", explicit_zero_prob=False, use_fast_transformer=False, pre_norm=False,
    )


def rename_flash_keys(state):
    """The flash-attn parameter names the checkpoints were saved with, as PyTorch attention names them."""
    out = {}
    for key, value in state.items():
        for pattern, repl in FLASH_RENAMES:
            key = pattern.sub(repl, key)
        out[key] = value
    return out


def load_pretrained(model, path, required_prefixes=("encoder.", "value_encoder.", "transformer_encoder.")):
    """Copy a checkpoint's weights onto `model` where the name and shape match (upstream's
    load_pretrained), and refuse one that leaves any encoder or transformer weight unloaded: a
    rename that stopped matching would otherwise run a randomly initialized model."""
    import torch

    state = rename_flash_keys(torch.load(path, map_location="cpu", weights_only=True))
    own = model.state_dict()
    loaded = {k: v for k, v in state.items() if k in own and tuple(v.shape) == tuple(own[k].shape)}
    missing = [k for k in own if k.startswith(required_prefixes) and k not in loaded]
    if missing:
        raise RuntimeError(f"checkpoint {path} does not fill {len(missing)} weights, e.g. {missing[:3]}")
    own.update(loaded)
    model.load_state_dict(own)
    return sorted(set(own) - set(loaded))


def pad_batch(cells, idx, pad_id, pad_value):
    import torch

    width = max(len(cells[i][0]) for i in idx)
    ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
    values = torch.full((len(idx), width), float(pad_value), dtype=torch.float32)
    for row, i in enumerate(idx):
        n = len(cells[i][0])
        ids[row, :n] = torch.from_numpy(cells[i][0].astype(np.int64))
        values[row, :n] = torch.from_numpy(cells[i][1].astype(np.float32))
    return ids, values


def forward_cells(model, cells, pad_id, pad_value, batch_size, with_logits=False, log_every=50):
    """<cls> embeddings (L2-normalized, as embed_data returns them) and optionally class
    probabilities, in `cells` order."""
    import torch

    device = next(model.parameters()).device
    order = np.argsort([-len(c[0]) for c in cells], kind="stable")
    embs = [None] * len(cells)
    probs = [None] * len(cells) if with_logits else None
    start, batch, step = 0, batch_size, 0
    model.eval()
    while start < len(order):
        idx = order[start:start + batch]
        ids, values = pad_batch(cells, idx, pad_id, pad_value)
        ids, values = ids.to(device), values.to(device)
        try:
            with torch.no_grad(), _autocast(device):
                hidden = model._encode(ids, values, src_key_padding_mask=ids.eq(pad_id))
                cell_emb = hidden[:, 0, :]
                logits = model.cls_decoder(cell_emb) if with_logits else None
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            torch.cuda.empty_cache()
            batch = max(1, batch // 2)
            print(f"CUDA out of memory; forward batch now {batch}", flush=True)
            continue
        emb = cell_emb.float()
        emb = (emb / emb.norm(dim=1, keepdim=True).clamp_min(1e-12)).cpu().numpy()
        p = torch.softmax(logits.float(), dim=-1).cpu().numpy() if with_logits else None
        for row, i in enumerate(idx):
            embs[i] = emb[row]
            if with_logits:
                probs[i] = p[row]
        start += len(idx)
        step += 1
        if step % log_every == 0:
            print(f"  {start:,}/{len(order):,} cells", flush=True)
    return np.stack(embs).astype(np.float32), (np.stack(probs) if with_logits else None)


def _seed(seed=SEED):
    import random

    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


def _gpu_peak():
    """Peak memory of this process so far: host RSS, and on a GPU what tensors held and the allocator reserved."""
    import resource

    import torch

    peak = {"max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2)}
    if torch.cuda.is_available():
        peak["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        peak["gpu_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
        peak["gpu"] = torch.cuda.get_device_name(0)
    return peak


def check_labels(labels, column):
    present = labels.dropna().astype(str)
    present = present[present.str.strip() != ""]
    counts = present.value_counts()
    if len(counts) < 2:
        raise scio.InputError(f"The label column '{column}' needs at least 2 cell types; it has {len(counts)}.")
    if len(counts) > MAX_CLASSES:
        raise scio.InputError(f"The label column '{column}' has {len(counts)} cell types; the limit is {MAX_CLASSES}.")
    small = counts[counts < MIN_CELLS_PER_CLASS]
    if len(small):
        listed = ", ".join(f"{k} ({v})" for k, v in small.head(10).items())
        raise scio.InputError(
            f"Every cell type needs at least {MIN_CELLS_PER_CLASS} labelled cells to train and validate. "
            f"Too few: {listed}. Merge or remove those cell types."
        )
    return sorted(counts.index)


def split_labels(labels, validation_fraction, max_cells, seed=SEED):
    """(train, validation) index arrays over the cells with a label; caps training at max_cells.

    Split per cell type, so every type is in both parts: round(share x cells) of each type, at
    least one and never all of them, go to validation.
    """
    rng = np.random.default_rng(seed)
    labelled = np.flatnonzero(labels.notna().values & (labels.astype(str).str.strip() != "").values)
    y = labels.iloc[labelled].astype(str).values
    classes = np.unique(y)
    train, valid = [], []
    for c in classes:
        members = rng.permutation(labelled[y == c])
        held = min(len(members) - 1, max(1, int(round(len(members) * validation_fraction))))
        valid.append(members[:held])
        train.append(members[held:])
    train, valid = np.concatenate(train), np.concatenate(valid)
    if len(train) > max_cells:
        if max_cells < len(classes):
            raise scio.InputError(f"Allow at least {len(classes)} training cells, one per cell type.")
        train = cap_per_class(train, labels.iloc[train].astype(str).values, max_cells, seed)
    return np.sort(train), np.sort(valid)


def split_rows(obs, labels, cells, idx):
    """The rows tm.log_dataset fingerprints for the cells at `idx` (the dataset a run reports to Experiments).

    One row per cell: its id, its label and a sha256 of its tokens (gene ids and binned values, the input the model is trained
    and scored on). A cell id alone is no identity: 10x barcodes repeat across files, and a file whose counts or annotations
    changed keeps its ids. A DataFrame's index is not fingerprinted, so the id is a column.
    """
    import hashlib

    rows = []
    for i in idx:
        ids, values = cells[i]
        rows.append({
            "cell_id": str(obs.index[i]),
            "label": str(labels.iloc[i]),
            "tokens": hashlib.sha256(ids.tobytes() + values.tobytes()).hexdigest(),
        })
    return pd.DataFrame(rows, columns=["cell_id", "label", "tokens"])


def cap_per_class(idx, y, max_cells, seed=SEED):
    """max_cells of idx, in proportion to each class's share but never dropping a class."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    quota = np.maximum(1, np.floor(counts * max_cells / len(y))).astype(int)
    quota = np.minimum(quota, counts)
    while quota.sum() > max_cells:  # the floor of 1 can overshoot; trim the largest classes
        quota[np.argmax(quota)] -= 1
    picked = [rng.choice(idx[y == c], size=q, replace=False) for c, q in zip(classes, quota)]
    chosen = np.concatenate(picked)
    spare = max_cells - len(chosen)
    if spare:
        rest = np.setdiff1d(idx, chosen)
        chosen = np.concatenate([chosen, rng.choice(rest, size=spare, replace=False)])
    return chosen


def freeze_encoder(model):
    """The tutorial's freeze option: the gene and value embeddings, not the transformer layers."""
    frozen = 0
    for name, param in model.named_parameters():
        if "encoder" in name and "transformer_encoder" not in name:
            param.requires_grad = False
            frozen += param.numel()
    return frozen


def classification_metrics(y_true, y_pred, classes):
    from sklearn.metrics import accuracy_score, f1_score

    labels = list(range(len(classes)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
    }


def _batches(idx, batch_size, rng=None):
    order = rng.permutation(idx) if rng is not None else idx
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def read_classifier(model_dir):
    path = os.path.join(model_dir, CLASSIFIER_META)
    if not os.path.isfile(path) or not all(os.path.isfile(os.path.join(model_dir, f)) for f in MODEL_FILES):
        raise scio.InputError("The selected model is not an scGPT classifier; pick one trained with scGPT fine-tuning.")
    with open(path) as fh:
        meta = json.load(fh)
    if meta.get("base_model") not in MODELS or not meta.get("classes") or not meta.get("max_len"):
        raise scio.InputError("The selected scGPT classifier is incomplete; train it again.")
    return meta


# ---------------------------------------------------------------------------------------------
# tamarind-finetune: settings, training loop with reporting, artifact, inference
# ---------------------------------------------------------------------------------------------

SINGLECELL_MAX_INPUT_BYTES = 5 * 1024**3  # the built-in's upload ceiling (singlecell_inputs.py:27)
TRAIN_EXTENSIONS = (".h5ad",)
PREDICT_EXTENSIONS = (".h5ad", ".h5", ".zip")
SETTING_BOUNDS = {  # job_settings.js scgpt-finetune at the website pin; get_inputs.py scgpt_finetune validates the same
    "epochs": (1, 30),
    "learningRate": (1e-6, 1e-3),
    "batchSize": (4, 64),
    "validationFraction": (0.05, 0.5),
    "maxTrainingCells": (1000, 200000),
}


def check_settings(hp):
    """The built-in's get_inputs validation (whole_number_setting / decimal_setting / checkbox_setting)."""
    out = {}
    for key in ("epochs", "batchSize", "maxTrainingCells"):
        low, high = SETTING_BOUNDS[key]
        number = float(hp[key])
        if not math.isfinite(number) or number != int(number) or not low <= number <= high:
            raise scio.InputError(f"{key} must be a whole number from {low} to {high}, got {hp[key]!r}.")
        out[key] = int(number)
    for key in ("learningRate", "validationFraction"):
        low, high = SETTING_BOUNDS[key]
        number = float(hp[key])
        if not math.isfinite(number) or not low <= number <= high:
            raise scio.InputError(f"{key} must be a number from {low:g} to {high:g}, got {hp[key]!r}.")
        out[key] = number
    out["freezeEncoder"] = bool(hp["freezeEncoder"])
    return out


def resolve_input_file(value, name, extensions):
    """The staged file for input `name`. `value` is the input's value (a path, or a name under /app/inputs/)."""
    from pathlib import Path

    value = (value or os.environ.get(name) or "").strip()
    inputs_dir = Path(os.environ.get("TAMARIND_INPUTS_DIR", "/app/inputs"))
    candidates = []
    if value:
        candidates += [Path(value), inputs_dir / value, inputs_dir / Path(value).name]
    for path in candidates:
        if path.is_file():
            break
    else:
        found = sorted(p for p in inputs_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions) if inputs_dir.is_dir() else []
        named = [p for p in found if p.name.startswith(name)]
        path = (named or found or [None])[0]
    if path is None:
        raise scio.InputError("Upload a count matrix: an .h5ad file" + (", a 10x .h5 matrix, or a zipped 10x MTX folder." if ".zip" in extensions else "."))
    ext = path.suffix.lower()
    if ext not in extensions:
        raise scio.InputError(f"Unsupported file type {ext or '(none)'} for the count matrix. Upload " + (
            "an .h5ad file, a 10x .h5 matrix, or a zipped 10x MTX folder (.zip)." if ".zip" in extensions
            else "an .h5ad file: training needs each cell's cell type, which only an AnnData file can hold."))
    size = path.stat().st_size
    if size == 0:
        raise scio.InputError("The count-matrix file is empty.")
    if size > SINGLECELL_MAX_INPUT_BYTES:
        raise scio.InputError("The count-matrix file is larger than 5 GB.")
    return str(path)


def column_name(value, label):
    """A metadata column or layer name: a short plain string, or None when blank (singlecell_inputs.column_name_setting)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    value = str(value).strip()
    if len(value) > 128 or re.search(r"[\x00-\x1f\x7f]", value):
        raise scio.InputError(f"The {label} must be a plain column name of at most 128 characters.")
    return value


def make_job(path, gene_column=None, counts_layer=None, label_column=None):
    """The job dict the built-in's staging wrote to sc_input/job.json, for load_job_input / prepare."""
    return {
        "input_path": path,
        "input_format": scio.detect_format(path),
        "gene_column": gene_column,
        "counts_layer": counts_layer,
        "label_column": label_column,
    }


def write_model_dir(path, state, args_json, vocab, meta):
    """The complete artifact: what run_scgpt.py:553-564 wrote to out/model/ (and scgpt-inference reads)."""
    import torch

    os.makedirs(path, exist_ok=True)
    torch.save(state, os.path.join(path, "best_model.pt"))
    shutil.copy(args_json, os.path.join(path, "args.json"))
    with open(os.path.join(path, "vocab.json"), "w") as fh:
        json.dump(vocab, fh)
    with open(os.path.join(path, CLASSIFIER_META), "w") as fh:
        json.dump(meta, fh, indent=2)


def train_classifier(model, cells, label_ids, train_idx, valid_idx, settings, pad_id, pad_value, rng,
                     n_classes, on_best=None):
    """The tutorial's training loop; returns (the best epoch's weights, per-epoch history, the best epoch's step).

    tamarind-finetune: the loop is the built-in's (run_scgpt.py:458-513) line for line. Added: a per-batch
    train/loss series thinned by tm_track.Stride, per-epoch train/val series, validation macro/weighted F1 (computed
    from the argmax the validation pass already takes), and `on_best(step, metrics, best_state, epoch)` called when
    the validation loss improves, which saves a checkpoint.
    """
    import torch
    from torch import nn

    import tm_track

    device = next(model.parameters()).device
    amp = device.type == "cuda"
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=settings["learningRate"], eps=1e-4 if amp else 1e-8)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = nn.CrossEntropyLoss()
    labels = torch.as_tensor(label_ids, dtype=torch.long)
    batch_size = settings["batchSize"]
    best_loss, best_state, history = float("inf"), None, []
    best = tm_track.Best("val/loss", "min")
    steps_per_epoch = math.ceil(len(train_idx) / batch_size)
    stride = tm_track.Stride(total_steps=steps_per_epoch * settings["epochs"])
    step = 0
    for epoch in range(1, settings["epochs"] + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        model.train()
        total, seen = 0.0, 0
        for idx in _batches(train_idx, batch_size, rng):
            ids, values = pad_batch(cells, idx, pad_id, pad_value)
            ids, values = ids.to(device), values.to(device)
            with _autocast(device):
                out = model(ids, values, src_key_padding_mask=ids.eq(pad_id), CLS=True)
                loss = criterion(out["cls_output"], labels[idx].to(device))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
            scaler.step(optimizer)
            scaler.update()
            loss_value = loss.item()
            total += loss_value * len(idx)
            seen += len(idx)
            step += 1
            if stride(step):
                tm_track.log({"train/loss": loss_value, "train/lr": lr,
                              "epoch": epoch - 1 + seen / max(len(train_idx), 1)}, step=step)
        scheduler.step()
        valid_loss, correct = 0.0, 0
        predicted, truth = [], []
        model.eval()
        with torch.no_grad():
            for idx in _batches(valid_idx, batch_size):
                ids, values = pad_batch(cells, idx, pad_id, pad_value)
                ids, values = ids.to(device), values.to(device)
                with _autocast(device):
                    out = model(ids, values, src_key_padding_mask=ids.eq(pad_id), CLS=True)
                target = labels[idx].to(device)
                valid_loss += criterion(out["cls_output"].float(), target).item() * len(idx)
                correct += int((out["cls_output"].argmax(1) == target).sum().item())
                predicted.append(out["cls_output"].argmax(1).cpu().numpy())
                truth.append(target.cpu().numpy())
        row = {"epoch": epoch, "train_loss": total / max(seen, 1), "valid_loss": valid_loss / len(valid_idx),
               "valid_accuracy": correct / len(valid_idx), "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(f"epoch {epoch}: train loss {row['train_loss']:.4f}, validation loss {row['valid_loss']:.4f}, "
              f"accuracy {row['valid_accuracy']:.3f} ({row['seconds']}s)", flush=True)
        f1 = classification_metrics(np.concatenate(truth), np.concatenate(predicted), range(n_classes))
        metrics = {"train/epoch_loss": row["train_loss"], "val/loss": row["valid_loss"],
                   "val/accuracy": row["valid_accuracy"], "val/macro_f1": f1["macro_f1"],
                   "val/weighted_f1": f1["weighted_f1"], "train/lr": lr, "epoch": epoch}
        tm_track.log(metrics, step=step)
        if np.isfinite(row["valid_loss"]) and row["valid_loss"] < best_loss:
            best_loss = row["valid_loss"]
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best.update(metrics, step)
            if on_best is not None:
                on_best(step, metrics, best_state, epoch)
    if best_state is None:
        raise RuntimeError("training produced no finite validation loss")
    return best_state, history, best.step


def train(*, counts_file, label_column, checkpoint, gene_column, counts_layer, hp, ckpt_writer=None):
    """The built-in's run_finetune (run_scgpt.py:516-587), minus the final scoring of every cell and results.h5ad.

    ckpt_writer(step, metrics, save_fn, sidecar): tm_track.save_checkpoint, injected so tests can observe it.
    Returns a dict with the best step, classes and the best epoch's validation metrics.
    """
    import tm_track

    s = check_settings(hp)
    spec = model_spec(checkpoint or DEFAULT_MODEL)
    if not label_column:
        raise scio.InputError("Choose the cell metadata column that holds the cell types to learn.")
    job = make_job(resolve_input_file(counts_file, "countsFile", TRAIN_EXTENSIONS), gene_column, counts_layer, label_column)
    rng = _seed()
    args = read_args(spec["path"])
    pad_value = args.get("pad_value", -2)
    # The tutorial's tokenize_and_pad_batch gives <cls> the value 0.
    _, cells, stats, obs, vocab = prepare(job, spec["path"], FINETUNE_MAX_LEN, 0, rng, keep_original=False)
    if label_column not in obs.columns:
        raise scio.InputError(f"The label column '{label_column}' is not in the cell metadata (obs).")
    labels = obs[label_column]
    classes = check_labels(labels, label_column)
    class_index = {c: i for i, c in enumerate(classes)}
    label_ids = np.array([class_index.get(str(v), -1) if pd.notna(v) else -1 for v in labels.values])
    train_idx, valid_idx = split_labels(labels, s["validationFraction"], s["maxTrainingCells"])
    if len(train_idx) * s["epochs"] > MAX_CELL_EPOCHS:
        raise scio.InputError(
            f"{len(train_idx):,} training cells x {s['epochs']} epochs is more than {MAX_CELL_EPOCHS:,} "
            "(about 15 hours of training); lower the epochs or the maximum training cells."
        )
    print(f"Training on {len(train_idx):,} cells, validating on {len(valid_idx):,}; {len(classes)} cell types", flush=True)
    # Which cells were trained and validated on: each by id, label and a digest of the tokens the model sees, so two files
    # that reuse cell ids (10x barcodes) or one whose counts or annotations changed are not reported as the same set.
    tm_track.log_dataset_safe(split_rows(obs, labels, cells, train_idx), "train", name="scgpt train cells")
    tm_track.log_dataset_safe(split_rows(obs, labels, cells, valid_idx), "validation", name="scgpt validation cells")

    model = build_model(args, vocab, n_cls=len(classes), do_mvc=False)
    load_pretrained(model, os.path.join(spec["path"], "best_model.pt"))
    frozen = freeze_encoder(model) if s["freezeEncoder"] else 0
    model.to(_device())
    save = ckpt_writer or tm_track.save_checkpoint
    args_json = os.path.join(spec["path"], "args.json")

    best_metrics = {}

    def on_best(step, metrics, state, epoch):
        best_metrics.clear()
        best_metrics.update({k: v for k, v in metrics.items() if k.startswith("val/")})
        meta = {"classes": classes, "base_model": spec["name"], "label_column": label_column,
                "max_len": FINETUNE_MAX_LEN, "cls_value": 0, "n_bins": N_BINS, "best_epoch": epoch}
        # save_fn writes the COMPLETE artifact: the platform registers only this directory if it wins.
        save(step, metrics, lambda path: write_model_dir(path, state, args_json, vocab, meta),
             sidecar=meta, sidecar_name=CLASSIFIER_META)

    t0 = time.time()
    best_state, history, best_step = train_classifier(
        model, cells, label_ids, train_idx, valid_idx, s, vocab["<pad>"], pad_value, rng, len(classes), on_best)
    train_seconds = round(time.time() - t0, 1)
    best = min(history, key=lambda r: r["valid_loss"])
    return {"best_step": best_step, "best_epoch": best["epoch"], "best_metrics": dict(best_metrics),
            "classes": classes, "history": history,
            "train_cells": int(len(train_idx)), "validation_cells": int(len(valid_idx)), "frozen_parameters": int(frozen),
            "train_seconds": train_seconds, "stats": stats, "checkpoint": spec["dir"]}


class Classifier:
    """The built-in scgpt-inference (run_scgpt.py:601-623) behind load() / predict()."""

    def load(self, artifact_dir):
        import torch

        self.dir = str(artifact_dir)
        self.meta = read_classifier(self.dir)
        self.spec = model_spec(self.meta["base_model"])
        self.args = read_args(self.dir)
        self.pad_value = self.args.get("pad_value", -2)
        self.vocab = load_vocab(self.dir)
        model = build_model(self.args, self.vocab, n_cls=len(self.meta["classes"]), do_mvc=False)
        state = torch.load(os.path.join(self.dir, "best_model.pt"), map_location="cpu", weights_only=True)
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError:
            raise scio.InputError("The selected scGPT classifier is incomplete; train it again.")
        self.model = model.to(_device())

    def predict(self, counts_file, gene_column=None, counts_layer=None, out_dir="."):
        """Rows: cell_id, umap_1, umap_2, scgpt_label, scgpt_label_score; files written to out_dir."""
        job = make_job(resolve_input_file(counts_file, "countsFile", PREDICT_EXTENSIONS),
                       column_name(gene_column, "gene column"), column_name(counts_layer, "counts layer"))
        rng = _seed()
        original, cells, stats, _, vocab = prepare(job, self.dir, int(self.meta["max_len"]), self.meta.get("cls_value", 0), rng)
        t1 = time.time()
        embedding, probs = forward_cells(self.model, cells, vocab["<pad>"], self.pad_value, EMBED_BATCH, with_logits=True)
        stats.update({"checkpoint": self.spec["dir"], "classes": self.meta["classes"], "trained_on": self.meta.get("label_column"),
                      "inference_seconds": round(time.time() - t1, 1), **_gpu_peak()})
        _, table = scio.write_outputs(original, out_dir, TOOL, OUTPUT_KEY, embedding=embedding,
                                      labels=np.array(self.meta["classes"], dtype=object)[probs.argmax(1)],
                                      label_scores=probs.max(1), extra_summary=stats)
        return table.to_dict("records")
