"""Shared settings. Values can be overridden in the .env file."""
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "index"
EVAL_DIR = ROOT / "eval"

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
GEN_MODEL = os.getenv("GEN_MODEL", "gemini-flash-latest")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))      # smaller vectors = faster search, less disk
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))    # characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "5"))


def client() -> genai.Client:
    if not os.getenv("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY is missing. Copy .env.example to .env and paste your key.")
    return genai.Client()


def with_retry(fn, *args, tries=6, **kwargs):
    """Free tier has rate limits: wait and retry on 429 / temporary errors."""
    delay = 5
    for attempt in range(tries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if attempt < tries - 1 and any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")):
                print(f"  rate limited, waiting {delay}s...")
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            raise


def embed(texts, task_type):
    """Embed a list of strings. task_type: RETRIEVAL_DOCUMENT or RETRIEVAL_QUERY."""
    import numpy as np

    c = client()
    out = []
    for i in range(0, len(texts), 100):  # API accepts up to 100 texts per call
        batch = texts[i:i + 100]
        res = with_retry(
            c.models.embed_content,
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM),
        )
        out.extend(e.values for e in res.embeddings)
    vecs = np.array(out, dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12  # normalize -> dot product = cosine
    return vecs
