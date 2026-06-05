import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

try:
    import streamlit as st
    _STREAMLIT = True
except ImportError:
    _STREAMLIT = False

load_dotenv()

COLLECTION_NAME = "thumbnail_patterns"
QDRANT_PATH = Path(__file__).parent.parent / "qdrant_data"


def _load_dataset() -> list[dict]:
    path = Path(__file__).parent / "thumbnail_dataset.json"
    return json.loads(path.read_text())


def _build_store():
    dataset = _load_dataset()

    embedder = OllamaEmbeddings(
        model=os.getenv("EMBEDDING_MODEL"),
        base_url=os.getenv("OLLAMA_BASE_URL"),
    )

    client = QdrantClient(path=str(QDRANT_PATH))

    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        descriptions = [entry["description"] for entry in dataset]
        vectors = embedder.embed_documents(descriptions)

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
        )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                PointStruct(
                    id=i,
                    vector=vectors[i],
                    payload={
                        "description": dataset[i]["description"],
                        "niche":       dataset[i]["niche"],
                        "sub_niche":   dataset[i]["sub_niche"],
                        "mood":        dataset[i]["mood"],
                        "composition": dataset[i]["composition"],
                        "color_tone":  dataset[i]["color_tone"],
                        "objects":     dataset[i]["objects"],
                    },
                )
                for i in range(len(dataset))
            ],
        )
        print(f"RAG store built — {len(dataset)} thumbnails indexed.")
    else:
        print("RAG store loaded from qdrant_data/ (already exists)")

    return client, embedder


if _STREAMLIT:
    @st.cache_resource
    def _get_store():
        return _build_store()
else:
    _client = None
    _embedder = None

    def _get_store():
        global _client, _embedder
        if _client is None:
            _client, _embedder = _build_store()
        return _client, _embedder


def retrieve(query: str, top_k: int = 3) -> list[dict]:
    """Return top_k most relevant thumbnail entries for a given query."""
    client, embedder = _get_store()

    query_vector = embedder.embed_query(query)

    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=top_k,
    )

    return [hit.payload for hit in results]


# ── Quick test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    query = "hiking trip in the Alps with mountain views"
    print(f"Query: {query}\n")

    results = retrieve(query)
    for i, r in enumerate(results, 1):
        print(f"{i}. [{r['niche']} / {r['sub_niche']}] mood={r['mood']}")
        print(f"   {r['description']}")
        print(f"   objects: {r['objects']}\n")
