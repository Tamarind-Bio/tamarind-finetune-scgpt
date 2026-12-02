# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `third_party/scGPT-LICENSE-MIT.txt` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| scGPT (bowang-lab/scGPT @ cebd6fae) | MIT, Copyright (c) 2022 suber | https://github.com/bowang-lab/scGPT | licence text in `third_party/scGPT-LICENSE-MIT.txt` |
| scGPT checkpoints | UNRESOLVED: the authors state no licence (Google Drive release). The Hugging Face mirrors used for the bake (perturblab/scgpt-*, tdc/scGPT) carry a `mit` tag set by the uploader, not by the authors | https://github.com/bowang-lab/scGPT | OPEN: keep this repo private until someone decides |
