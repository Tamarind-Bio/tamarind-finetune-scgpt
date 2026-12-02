"""Build-time only: download the scGPT base checkpoints and the gene table, verify every file, write them under DEST.

Run by the Dockerfile (the runtime has no network):  python bake_weights.py /opt/scgpt-weights

Checkpoints: the eight folders bowang-lab/scGPT's README links on Google Drive, as mirrored on the Hugging Face Hub
(perturblab/scgpt-*), pinned to a commit and verified against the sha256 in weights_manifest.json. The mirror is
byte-identical to the Drive release for the one checkpoint compared (blood, sha256 56e68896...), see README.
Gene table: gene_info.csv, the attachment bowang-lab/scGPT's README links, turned into gene_symbols.tsv (ensembl_id,
symbol) exactly as the built-in scgpt image's make_gene_symbols.py does (the output is byte-identical to its table).
Standard library only.
"""
import csv
import hashlib
import io
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
GENE_INFO_URL = "https://github.com/bowang-lab/scGPT/files/13243634/gene_info.csv"
GENE_INFO_SHA256 = "ae60243501b343487c766817d0957a6231182af5129ce6b940024dc647161256"
GENE_SYMBOLS_SHA256 = "356d03651e3873549d0d8f93ae85f0d08bd4b86050e5099aac1eb7eaaf051ac9"


def fetch(url, dest, size, sha256):
    digest = hashlib.sha256()
    total = 0
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as out:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
            out.write(chunk)
    if total != size or digest.hexdigest() != sha256:
        os.remove(tmp)
        raise SystemExit(f"{url}: got {total} bytes sha256 {digest.hexdigest()}, expected {size} bytes sha256 {sha256}")
    os.replace(tmp, dest)
    print(f"ok {dest} ({total} bytes)", flush=True)


def gene_symbols(csv_path):
    """The built-in scgpt image's make_gene_symbols.py, verbatim logic."""
    with open(csv_path, newline="") as fh:
        rows = [(r["feature_id"].split(".")[0], r["feature_name"]) for r in csv.DictReader(fh)
                if r["feature_id"] and r["feature_name"]]
    out = io.StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(["ensembl_id", "symbol"])
    writer.writerows(sorted(set(rows)))
    return out.getvalue()


def main(dest):
    with open(os.path.join(HERE, "weights_manifest.json")) as fh:
        manifest = json.load(fh)
    for name, entry in manifest.items():
        folder = os.path.join(dest, entry["dir"])
        os.makedirs(folder, exist_ok=True)
        for filename, info in entry["files"].items():
            url = f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/{filename}"
            fetch(url, os.path.join(folder, filename), info["size"], info["sha256"])
    csv_path = os.path.join(dest, "gene_info.csv")
    with urllib.request.urlopen(GENE_INFO_URL, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != GENE_INFO_SHA256:
        raise SystemExit("gene_info.csv does not match the pinned sha256")
    with open(csv_path, "wb") as fh:
        fh.write(data)
    text = gene_symbols(csv_path)
    if hashlib.sha256(text.encode()).hexdigest() != GENE_SYMBOLS_SHA256:
        raise SystemExit("gene_symbols.tsv does not match the pinned sha256")
    with open(os.path.join(dest, "gene_symbols.tsv"), "w", newline="") as fh:
        fh.write(text)
    os.remove(csv_path)
    print("ok gene_symbols.tsv", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/opt/scgpt-weights")
