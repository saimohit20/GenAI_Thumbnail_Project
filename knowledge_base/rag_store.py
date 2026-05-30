from pathlib import Path
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from langchain_ollama import OllamaEmbeddings
import os

load_dotenv()

COLLECTION_NAME = "sd_patterns"

# Qdrant data folder — stored inside the project under qdrant_data/
QDRANT_PATH = Path(__file__).parent.parent / "qdrant_data"

# Module-level singletons — built once on first use
_client = None
_embedder = None


def _load_patterns() -> list[str]:
    """Read patterns.txt and return non-empty, non-comment lines."""
    path = Path(__file__).parent / "patterns.txt"
    lines = path.read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def _build_store():
    """Load patterns into Qdrant, stored in the project's qdrant_data/ folder."""
    patterns = _load_patterns()

    embedder = OllamaEmbeddings(
        model=os.getenv("EMBEDDING_MODEL"),
        base_url=os.getenv("OLLAMA_BASE_URL"),
    )

    # Point Qdrant to the project folder — data persists between runs
    client = QdrantClient(path=str(QDRANT_PATH))

    # Only create and fill the collection if it doesn't exist yet
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        vectors = embedder.embed_documents(patterns)
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
        )
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                PointStruct(id=i, vector=vectors[i], payload={"pattern": patterns[i]})
                for i in range(len(patterns))
            ],
        )
        print(f"RAG store built — {len(patterns)} patterns saved to qdrant_data/")
    else:
        print("RAG store loaded from qdrant_data/ (already exists)")

    return client, embedder


def _get_store():
    """Return the singleton client and embedder, building them on first call."""
    global _client, _embedder
    if _client is None:
        _client, _embedder = _build_store()
    return _client, _embedder


def retrieve(query: str, top_k: int = 3) -> list[str]:
    """Return the top_k most relevant SD prompt patterns for a given query."""
    client, embedder = _get_store()

    query_vector = embedder.embed_query(query)

    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=top_k,
    )

    return [hit.payload["pattern"] for hit in results]


# ── Quick test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    query = "exciting gaming montage video with intense action"
    print(f"Query: {query}\n")

    patterns = retrieve(query)
    for i, p in enumerate(patterns, 1):
        print(f"{i}. {p}")

