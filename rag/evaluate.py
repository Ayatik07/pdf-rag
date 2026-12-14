"""Step 3b: measure quality and speed. Writes eval/results.md.
- hit@k / recall@k: is the page the question came from among the top-k results?
- MRR: how high that page is ranked on average (1.0 = always first)
- retrieval latency p50 / p95"""
import json
import time

import numpy as np

from .config import CHUNK_SIZE, EMBED_DIM, EMBED_MODEL, EVAL_DIR, INDEX_DIR, TOP_K
from .retriever import Retriever


def main():
    items = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    stats = json.loads((INDEX_DIR / "stats.json").read_text(encoding="utf-8"))
    r = Retriever()
    ks = [1, 3, TOP_K]
    hits = {k: 0 for k in ks}
    rr, lat, misses = [], [], []
    for it in items:
        t0 = time.perf_counter()
        res = r.search(it["question"], k=max(ks))
        lat.append((time.perf_counter() - t0) * 1000)
        ranks = [i for i, h in enumerate(res, 1) if h["source"] == it["source"] and h["page"] == it["page"]]
        rank = ranks[0] if ranks else None
        rr.append(1 / rank if rank else 0)
        for k in ks:
            hits[k] += bool(rank and rank <= k)
        if not rank:
            misses.append(it["question"])
    n = len(items)
    lat = np.array(lat)
    lines = [
        "# Evaluation results", "",
        f"- Corpus: {stats['documents']} PDF documents, {stats['pages']} pages, {stats['chunks']} chunks",
        f"- Embeddings: {EMBED_MODEL}, {EMBED_DIM} dims; chunk size {CHUNK_SIZE} chars",
        f"- Test set: {n} questions", "",
        "| Metric | Value |", "|---|---|",
        *[f"| hit@{k} | {hits[k] / n:.0%} |" for k in ks],
        f"| MRR@{max(ks)} | {np.mean(rr):.2f} |",
        f"| Retrieval latency p50 | {np.percentile(lat, 50):.0f} ms |",
        f"| Retrieval latency p95 | {np.percentile(lat, 95):.0f} ms |", "",
        "## Missed questions", *[f"- {m}" for m in misses],
    ]
    (EVAL_DIR / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
