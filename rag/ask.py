"""Step 2: ask a question. Usage:  python -m rag.ask "your question" """
import sys
import time

from .config import GEN_MODEL, client, with_retry
from .retriever import Retriever

PROMPT = """You are a helpful study assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say you don't know. Cite sources like [file, p. N].
Answer in the same language as the question.

Context:
{context}

Question: {question}
Answer:"""


def answer(question, retriever):
    t0 = time.perf_counter()
    hits = retriever.search(question)
    t1 = time.perf_counter()
    context = "\n\n".join(f"[{h['source']}, p. {h['page']}]\n{h['text']}" for h in hits)
    res = with_retry(client().models.generate_content, model=GEN_MODEL,
                     contents=PROMPT.format(context=context, question=question))
    t2 = time.perf_counter()
    return res.text, hits, (t1 - t0) * 1000, (t2 - t1) * 1000


def main():
    r = Retriever()
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else None
    while True:
        q = questions.pop() if questions else input("\nQuestion (empty to quit): ").strip()
        if not q:
            break
        text, hits, ret_ms, gen_ms = answer(q, r)
        print("\n" + text)
        print("\nSources:")
        for h in hits:
            print(f"  {h['score']:.3f}  {h['source']} p.{h['page']}")
        print(f"\nretrieval {ret_ms:.0f} ms | generation {gen_ms:.0f} ms | total {ret_ms + gen_ms:.0f} ms")
        if questions is not None:
            break


if __name__ == "__main__":
    main()
