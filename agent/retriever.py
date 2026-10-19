import chromadb
from chromadb.config import Settings

from .config import COLLECTION_NAME, DB_DIR, TOP_K


class Retriever:
    def __init__(self) -> None:
        client = chromadb.PersistentClient(path=str(DB_DIR), settings=Settings(anonymized_telemetry=False))
        self._collection = client.get_or_create_collection(COLLECTION_NAME)

    @property
    def total_chunks(self) -> int:
        return self._collection.count()

    def sources(self) -> dict[str, int]:
        got = self._collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for meta in got["metadatas"]:
            counts[meta["source"]] = counts.get(meta["source"], 0) + 1
        return dict(sorted(counts.items()))

    def search(self, query: str, k: int | None = None, source: str | None = None) -> list[dict]:
        total = self.total_chunks
        if total == 0:
            return []
        k = min(k or TOP_K, total)
        where = {"source": source} if source else None
        res = self._collection.query(query_texts=[query], n_results=k, where=where)
        hits = []
        for i in range(len(res["ids"][0])):
            hits.append(
                {
                    "id": res["ids"][0][i],
                    "text": res["documents"][0][i],
                    "source": res["metadatas"][0][i]["source"],
                    "heading": res["metadatas"][0][i]["heading"],
                    "distance": res["distances"][0][i],
                }
            )
        return hits

    def all_chunks_sorted(self, source: str) -> list[str]:
        got = self._collection.get(where={"source": source}, include=["documents", "metadatas"])
        pairs = sorted(zip(got["metadatas"], got["documents"]), key=lambda pair: pair[0]["chunk_index"])
        return [doc for _, doc in pairs]
