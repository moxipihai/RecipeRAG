"""Local Markdown corpus, vector cache and reciprocal rank fusion."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tempfile

import jieba
import numpy as np
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter
from .config import ROOT
from .embeddings import BGE, MODEL

REPO = ROOT / "data/dishes"


class Corpus:
    def __init__(self, root=REPO):
        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "菜谱"), ("##", "章节"), ("###", "小节")],
            strip_headers=False,
        )
        self.parents = {}
        self.chunks = []
        for file in sorted(root.rglob("*.md")):
            pid = file.relative_to(root).as_posix()
            meta = dict(parent_id=pid, source=str(file), dish_name=file.stem)
            text = file.read_text(encoding="utf8")
            self.parents[pid] = Document(page_content=text, metadata=meta)
            for part in splitter.split_text(text):
                part.metadata.update(meta)
                part.page_content = file.stem + "\n" + part.page_content
                self.chunks.append(part)
        self.documents = list(self.parents.values())
        if not self.chunks:
            raise FileNotFoundError("请先运行 python scripts/prepare.py")

    def get_parent_documents(self, hits):
        ids = dict.fromkeys(d.metadata["parent_id"] for d in hits)
        return [self.parents[i] for i in ids]


def fuse(*lists, k=60):
    scores = defaultdict(float)
    docs = {}
    for group in lists:
        for rank, hit in enumerate(group, 1):
            key = (hit.metadata["parent_id"], hit.page_content)
            scores[key] += 1 / (k + rank)
            docs[key] = hit
    return [
        Document(
            page_content=docs[i].page_content,
            metadata={**docs[i].metadata, "rrf_score": scores[i]},
        )
        for i in sorted(scores, key=scores.get, reverse=True)
    ]


class Hybrid:
    def __init__(self, store, chunks):
        self.store = store
        self.lexical = BM25Retriever.from_documents(
            chunks, preprocess_func=jieba.lcut, k=5
        )

    def hybrid_search(self, q, limit=5):
        return fuse(self.store.similarity_search(q, k=5), self.lexical.invoke(q))[
            :limit
        ]


def build():
    corpus = Corpus()
    encoder = BGE()
    texts = [c.page_content for c in corpus.chunks]
    digest = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode())
    for asset in ("model_quantized.onnx", "tokenizer.json"):
        digest.update((MODEL / asset).read_bytes())
    folder = ROOT / ".cache"
    folder.mkdir(exist_ok=True)
    path = folder / (digest.hexdigest() + ".npy")
    if not path.exists():
        vectors = np.asarray(encoder.embed_documents(texts), dtype="float32")
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            np.save(f, vectors)
        Path(f.name).replace(path)
    vectors = np.load(path, allow_pickle=False)
    store = FAISS.from_embeddings(
        zip(texts, vectors.tolist(), strict=True),
        encoder,
        metadatas=[c.metadata for c in corpus.chunks],
    )
    return corpus, Hybrid(store, corpus.chunks)


if __name__ == "__main__":
    data, search = build()
    print(len(data.documents), "recipes,", len(data.chunks), "chunks")
