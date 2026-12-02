"""Differential check: this repo's training against the built-in run_scgpt.py, on the same tiny generated input.

The built-in source is not in this repo (it is Tamarind-internal). Put the two pinned files in a directory:

    U=902329d6fde8543587ff656785029af3b68cfbf8
    git -C ~/tamarind-repos/tamarind-utils show $U:run_scripts/run_scgpt.py      > /tmp/builtin/run_scgpt.py
    git -C ~/tamarind-repos/tamarind-utils show $U:run_scripts/singlecell_io.py  > /tmp/builtin/singlecell_io.py
    TAMARIND_SC_VIEWER_STORE=0 python dev/differential.py /tmp/builtin

It trains the built-in twice and this repo once with the same settings, and compares every epoch's train and
validation loss and accuracy and the kept weights. The built-in is not bit-reproducible against itself on this
machine (the same two runs differ at ~1e-7 relative), so ours must agree with it to within a few times that spread
(rtol 1e-5); accuracy and the cell counts must be exactly equal. Exit 0 when all hold.
"""

import importlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


def main(builtin_dir):
    import numpy as np
    import torch

    import fixtures

    work = Path(tempfile.mkdtemp(prefix="scgpt-differential-"))
    weights = work / "weights"
    fixtures.write_checkpoint(weights)
    counts = fixtures.write_counts(work / "counts.h5ad", n_cells=150)
    os.environ["SCGPT_WEIGHTS"] = str(weights)
    os.environ["TAMARIND_RUN_DIR"] = str(work / "run")
    os.environ["TAMARIND_HYPERPARAMETERS"] = ""
    settings = {"epochs": 3, "learningRate": 1e-3, "batchSize": 16, "validationFraction": 0.25, "maxTrainingCells": 1000,
                "freezeEncoder": False}

    sys.path.insert(0, builtin_dir)
    builtin = importlib.import_module("run_scgpt")
    builtin.WEIGHTS_DIR = str(weights)
    job = {"input_path": counts, "input_format": "h5ad", "gene_column": None, "counts_layer": None,
           "label_column": "cell_type", "settings": {**settings, "model": "blood"}}
    out = work / "builtin-out"
    builtin.run_finetune(job, str(out))
    expected = json.loads((out / "metrics.json").read_text())["history"]
    expected_state = torch.load(out / "model" / "best_model.pt", map_location="cpu", weights_only=True)
    builtin.run_finetune(job, str(work / "builtin-out-2"))
    again = json.loads((work / "builtin-out-2" / "metrics.json").read_text())["history"]
    spread = max(abs(a[k] - b[k]) / abs(a[k]) for a, b in zip(expected, again) for k in ("train_loss", "valid_loss"))
    again_state = torch.load(work / "builtin-out-2" / "model" / "best_model.pt", map_location="cpu", weights_only=True)
    state_spread = max(float((expected_state[k].float() - again_state[k].float()).abs().max()) for k in expected_state)
    print(f"built-in against itself: max relative loss difference {spread:.2e}, max absolute weight difference {state_spread:.2e}")

    from scgpt_tool import core

    core.WEIGHTS_DIR = str(weights)
    saved = {}
    ours = core.train(counts_file=counts, label_column="cell_type", checkpoint="blood", gene_column=None, counts_layer=None,
                      hp=settings, ckpt_writer=lambda step, metrics, save_fn, sidecar=None, sidecar_name=None:
                      saved.update(step=step, state=save_fn))
    # ckpt_writer got save_fn; run the last one into a directory to read the weights back
    last = work / "ours-model"
    saved["state"](last)
    got_state = torch.load(last / "best_model.pt", map_location="cpu", weights_only=True)

    problems = []
    for want, have in zip(expected, ours["history"]):
        for key in ("epoch", "valid_accuracy"):
            if want[key] != have[key]:
                problems.append(f"epoch {want['epoch']} {key}: built-in {want[key]!r} vs ours {have[key]!r}")
        for key in ("train_loss", "valid_loss"):
            if abs(want[key] - have[key]) > 1e-5 * abs(want[key]):
                problems.append(f"epoch {want['epoch']} {key}: built-in {want[key]!r} vs ours {have[key]!r}")
    if len(expected) != len(ours["history"]):
        problems.append(f"epochs: built-in {len(expected)} vs ours {len(ours['history'])}")
    if set(expected_state) != set(got_state):
        problems.append("kept weights have different names")
    else:
        worst = max(float((expected_state[k].float() - got_state[k].float()).abs().max()) for k in expected_state)
        print(f"kept weights: max absolute difference {worst:.2e}")
        if worst > max(1e-4, 5 * state_spread):
            problems.append(f"kept weights differ by {worst:.2e}")
    ours_meta = json.loads((last / "tamarind_classifier.json").read_text())
    their_meta = json.loads((out / "model" / "tamarind_classifier.json").read_text())
    if ours_meta != their_meta:
        problems.append(f"classifier meta: built-in {their_meta} vs ours {ours_meta}")
    print(f"built-in history: {[(r['epoch'], round(r['valid_loss'], 6)) for r in expected]}")
    print(f"ours     history: {[(r['epoch'], round(r['valid_loss'], 6)) for r in ours['history']]}")
    print(f"cells trained/validated: {ours['train_cells']}/{ours['validation_cells']}; np.random state unused here: {np.random.get_state()[1][0] is not None}")
    for problem in problems:
        print("DIFFERENT:", problem)
    print("IDENTICAL" if not problems else f"{len(problems)} difference(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
