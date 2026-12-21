"""Fetch data only. Never execute code from the corpus checkout."""

import hashlib
from pathlib import Path
import subprocess
import tempfile
import shutil
import requests

ROOT = Path(__file__).resolve().parents[1]
REV = "df20779771cedf72f74f2c2d83a8a706fe23a605"
SOURCE = "https://github.com/moxipihai/all-in-rag.git"
ASSETS = {
    "onnx/model_quantized.onnx": "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
}


def model():
    folder = ROOT / "models/bge-small-zh-v1.5"
    folder.mkdir(parents=True, exist_ok=True)
    for remote, digest in ASSETS.items():
        dest = folder / Path(remote).name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
            continue
        url = "https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/main/" + remote
        response = requests.get(url, timeout=(15, 120))
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {remote}")
        dest.write_bytes(response.content)


def corpus():
    dest = ROOT / "data/dishes"
    if dest.exists():
        if len(list(dest.rglob("*.md"))) != 323:
            raise ValueError(
                "Unexpected corpus size. Back up data/dishes and move it aside first."
            )
        return
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:

        def git(*args):
            subprocess.run(["git", *args], cwd=tmp, check=True)

        git("init", "--quiet")
        git("remote", "add", "origin", SOURCE)
        git("config", "remote.origin.promisor", "true")
        git("config", "remote.origin.partialclonefilter", "blob:none")
        git("fetch", "--depth=1", "--filter=blob:none", "origin", REV)
        git("sparse-checkout", "set", "--no-cone", "/data/C8/cook/dishes/**/*.md")
        git("checkout", "--detach", REV)
        tree = Path(tmp) / "data/C8/cook/dishes"
        if len(list(tree.rglob("*.md"))) != 323:
            raise ValueError("Incomplete download")
        shutil.move(tree, dest)


if __name__ == "__main__":
    corpus()
    model()
    print("Ready: 323 recipes and BGE ONNX")
