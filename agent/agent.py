from .llm import stream_chat
from .retriever import Retriever

SYSTEM_PROMPT = (
    "You are a precise document assistant. Answer the user's questions using ONLY the "
    "numbered context excerpts from their documents.\n"
    "Rules:\n"
    "- Cite the excerpt numbers you used in square brackets, e.g. [1] or [2][4]. Never use any other bracket style.\n"
    "- If the context does not contain the answer, say you could not find it in the documents.\n"
    "- Be concise. Use markdown formatting (bullets, bold) when helpful."
)


class DocumentAgent:
    def __init__(self) -> None:
        self.retriever = Retriever()
        self.history: list[dict] = []
        self.last_hits: list[dict] = []

    def reset(self) -> None:
        self.history.clear()
        self.last_hits.clear()

    def retrieve(self, question: str) -> list[dict]:
        self.last_hits = self.retriever.search(question)
        return self.last_hits

    @staticmethod
    def _context_block(hits: list[dict]) -> str:
        if not hits:
            return "(No document excerpts available. The user may not have loaded a document yet.)"
        parts = [
            f"[{i}] source: {hit['source']} | section: {hit['heading']}\n{hit['text']}"
            for i, hit in enumerate(hits, 1)
        ]
        return "\n\n---\n\n".join(parts)

    def answer_stream(self, question: str, hits: list[dict] | None = None):
        if hits is None:
            hits = self.retrieve(question)
        messages = (
            [{"role": "system", "content": SYSTEM_PROMPT}]
            + self.history[-12:]
            + [
                {
                    "role": "user",
                    "content": f"Context excerpts:\n\n{self._context_block(hits)}\n\nQuestion: {question}",
                }
            ]
        )
        reply = ""
        for token in stream_chat(messages):
            reply += token
            yield token
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": reply})

    def summary_stream(self, source: str, max_chars: int = 24000):
        joined = ""
        for chunk in self.retriever.all_chunks_sorted(source):
            if len(joined) + len(chunk) + 2 > max_chars:
                break
            joined += chunk + "\n\n"
        messages = [
            {
                "role": "system",
                "content": "You summarize documents clearly and completely. Use markdown with short sections and bullets.",
            },
            {
                "role": "user",
                "content": (
                    f"Summarize the following document ({source}). Cover its main topics, "
                    f"key points and any conclusions.\n\nDOCUMENT:\n{joined}"
                ),
            },
        ]
        yield from stream_chat(messages)
