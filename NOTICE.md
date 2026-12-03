# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `third_party/scGPT-LICENSE-MIT.txt` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| scGPT (bowang-lab/scGPT @ cebd6fae) | MIT, Copyright (c) 2022 suber | https://github.com/bowang-lab/scGPT | licence text in `third_party/scGPT-LICENSE-MIT.txt` |
| scGPT checkpoints | MIT, assumed. Assumed the same as the tool's code (Kyle's rule, 2026-12-03: where no weights licence is stated, use the code's). Checked 2026-12-03: the upstream README lists the checkpoints (Google Drive) in its Model Zoo inside an MIT repository without a separate licence; the Hugging Face mirrors used for the bake (perturblab/scgpt-*, tdc/scGPT) carry an `mit` tag, which the uploaders set | https://github.com/bowang-lab/scGPT | weights; not stored in this repository. Confirm with the authors if this goes public. |
