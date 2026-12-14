"""Load the index and find the chunks most similar to a question."""
import json

import numpy as np

from .config import INDEX_DIR, TOP_K, embed


class Retriever:
    def __init__(self):
        if not (INDEX_DIR / "embeddings.npy").exists():
            raise SystemExit("Index not found. Run first:  python -m rag.ingest")
        self.vecs = np.load(INDEX_DIR / "embeddings.npy")
        self.chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))

    def search(self, question, k=TOP_K):
        q = embed([question], "RETRIEVAL_QUERY")[0]
        scores = self.vecs @ q  # cosine similarity (vectors are normalized)
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]
