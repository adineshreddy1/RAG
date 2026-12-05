"""All LLM calls: summaries, query rewriting, answer generation."""
import ollama

from rag.config import LLM_MODEL


def _ask(prompt: str) -> str:
    r = ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}])
    return r["message"]["content"].strip()


def doc_summary(text: str) -> str:
    return _ask("Summarize what this document is about in one sentence:\n\n" + text[:3000])


def condense_question(question: str, history) -> str:
    if not history:
        return question
    convo = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-4:])
    return _ask(
        "Given the conversation, rewrite the last question as a standalone search query. "
        f"Return only the query.\n\n{convo}\n\nLast question: {question}"
    ) or question


def generate_question(passage: str) -> str:
    return _ask("Write ONE specific question that this passage answers. Return only the question.\n\n" + passage[:1500])


def answer_stream(question: str, history, hits):
    context = "\n\n".join(f"[{h['meta']['source']} #{h['meta']['chunk']}]\n{h['text']}" for h in hits)
    system = (
        "You are a helpful assistant. Answer ONLY using the context below. "
        "If the answer is not in the context, say you don't know. "
        "Cite sources like [file #chunk].\n\nContext:\n" + context
    )
    messages = [{"role": "system", "content": system}] + history[-6:] + [{"role": "user", "content": question}]
    for part in ollama.chat(model=LLM_MODEL, messages=messages, stream=True):
        yield part["message"]["content"]
