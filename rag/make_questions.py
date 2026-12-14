"""Step 3a: build a test set. Picks random chunks and asks Gemini to write one question
that can be answered ONLY from that chunk. Saves eval/questions.json.
Usage:  python -m rag.make_questions 30"""
import json
import random
import sys

from .config import EVAL_DIR, GEN_MODEL, INDEX_DIR, client, with_retry

PROMPT = """Write ONE specific question that can be answered using only this text.
The question must not mention "the text" or "the passage". Return only the question.

Text:
{text}"""


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
    good = [c for c in chunks if len(c["text"]) > 300]  # skip tiny chunks (titles, page numbers)
    random.seed(42)
    sample = random.sample(good, min(n, len(good)))
    items = []
    for i, c in enumerate(sample, 1):
        q = with_retry(client().models.generate_content, model=GEN_MODEL,
                       contents=PROMPT.format(text=c["text"])).text.strip()
        items.append({"question": q, "source": c["source"], "page": c["page"], "chunk_id": c["id"]})
        print(f"{i}/{len(sample)}  {q}")
    EVAL_DIR.mkdir(exist_ok=True)
    (EVAL_DIR / "questions.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nSaved {len(items)} questions to eval/questions.json — open it and delete any bad ones.")


if __name__ == "__main__":
    main()
