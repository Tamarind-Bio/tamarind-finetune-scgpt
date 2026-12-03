# scGPT cell-type classifier fine-tuning and serving. Public base image only; no network at run time.
# torch 2.5.1 and the pins below are the built-in scgpt image's (its requirements file).
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1

# The SDK from a pinned commit of the public repo: PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter.
# The scGPT package from the pinned upstream commit whose scgpt/ tree is the one the built-in image ships
# (bowang-lab/scGPT cebd6fae..., MIT), installed without its dependency list (the built-in does the same).
RUN pip install \
        numpy==1.26.4 pandas==2.2.3 scipy==1.14.1 scikit-learn==1.5.2 anndata==0.11.3 scanpy==1.11.1 \
        pynndescent==0.6.0 umap-learn==0.5.7 numba==0.60.0 h5py==3.12.1 datasets==2.21.0 pyarrow==17.0.0 \
        matplotlib==3.9.2 seaborn==0.13.2 ipython==8.29.0 networkx==3.4.2 einops==0.8.0 tqdm==4.67.1 \
        typing_extensions==4.12.2 \
    && pip install --no-deps \
        https://github.com/bowang-lab/scGPT/archive/cebd6fae655b9c585a4807daa3ac31bb764f06b4.tar.gz \
    && pip install \
        https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz

# Base checkpoints (8) and the Ensembl-to-symbol gene table, baked OUTSIDE /app (uploaded source replaces /app).
# Every file is pinned to a commit / URL and verified against a sha256 (weights_manifest.json, bake_weights.py).
COPY weights_manifest.json bake_weights.py /opt/scgpt-build/
RUN python /opt/scgpt-build/bake_weights.py /opt/scgpt-weights \
    && rm -rf /opt/scgpt-build \
    && chmod -R a+rX /opt/scgpt-weights

# The tool runs as a non-root user: numba and matplotlib caches go to /tmp.
ENV SCGPT_WEIGHTS=/opt/scgpt-weights \
    MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled

WORKDIR /app
COPY . /app
