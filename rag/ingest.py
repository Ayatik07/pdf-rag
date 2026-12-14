"""Step 1: read PDFs from data/, split into chunks, embed them, save the index."""
import json
import time

import numpy as np
from pypdf import PdfReader

from .config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, INDEX_DIR, embed


def split(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = " ".join(text.split())
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # try to cut at a sentence/word boundary
            cut = max(text.rfind(". ", start, end), text.rfind(" ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def main():
    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found. Put some .pdf files into {DATA_DIR}")
    chunks = []
    pages_total = 0
    for pdf in pdfs:
        reader = PdfReader(str(pdf))
        pages_total += len(reader.pages)
        for page_no, page in enumerate(reader.pages, start=1):
            for piece in split(page.extract_text() or ""):
                chunks.append({"id": len(chunks), "source": pdf.name, "page": page_no, "text": piece})
        print(f"read {pdf.name}: {len(reader.pages)} pages")
    print(f"\n{len(pdfs)} documents, {pages_total} pages -> {len(chunks)} chunks. Embedding...")

    t0 = time.perf_counter()
    vecs = embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    took = time.perf_counter() - t0

    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "embeddings.npy", vecs)
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    stats = {"documents": len(pdfs), "pages": pages_total, "chunks": len(chunks),
             "embedding_dim": int(vecs.shape[1]), "indexing_seconds": round(took, 1)}
    (INDEX_DIR / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(f"done in {took:.1f}s -> saved to {INDEX_DIR}")
    print(stats)


if __name__ == "__main__":
    main()
