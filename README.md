# PDF RAG — ask questions about your PDFs

A small Retrieval-Augmented Generation (RAG) system: it indexes PDF documents, finds the most
relevant passages for a question and lets Gemini answer **with page-level citations**.
It also includes an evaluation script that measures retrieval quality (hit@k, MRR) and latency.

## How it works

```
PDFs ──► text per page ──► chunks (800 chars, 150 overlap) ──► Gemini embeddings (768-dim)
                                                                    │
question ──► query embedding ──► cosine similarity (NumPy) ──► top-5 chunks ──► Gemini answer + [file, p. N]
```

- **Embeddings:** `gemini-embedding-001` with separate `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types
- **Vector search:** exact cosine search in NumPy (fast enough for thousands of chunks, no extra database)
- **Generation:** Gemini, answer only from retrieved context, cite sources
- **Evaluation:** synthetic test set (one question generated per random chunk), then hit@1/3/5, MRR and p50/p95 retrieval latency

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # then paste your Gemini API key into .env

# put your PDFs into data/
python -m rag.ingest               # build the index
python -m rag.ask "What is pipelining?"
python -m rag.make_questions 30    # generate a test set
python -m rag.evaluate             # metrics -> eval/results.md
```

## Results

See [`eval/results.md`](eval/results.md) — filled in after running the evaluation.

## Design decisions & what I'd change

- Fixed-size character chunks per page: simple and keeps exact page citations, but can cut a topic in half.
- Exact NumPy search instead of a vector DB: zero setup; would switch to FAISS/pgvector for 100k+ chunks.
- Synthetic test questions: fast to build, but they are biased toward the wording of the chunk;
  a hand-written test set would be more honest.
