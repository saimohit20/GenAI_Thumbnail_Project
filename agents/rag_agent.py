import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from knowledge_base.rag_store import retrieve
from models import RAGResult
from models.schemas import RetrievedEntry


def run_rag_agent(video_description: str) -> RAGResult:
    """
    Query the RAG store with the video description.
    Returns the top 3 most relevant thumbnail design examples.
    """
    hits = retrieve(query=video_description, top_k=3)
    entries = [RetrievedEntry(**hit) for hit in hits]

    # ── Debug: log RAG retrieval to console ────────────────────────────────
    print("\n" + "="*60)
    print("DEBUG — RAG Retrieval")
    print("="*60)
    print(f"Query: {video_description}")
    for i, e in enumerate(entries, 1):
        print(f"\n  [{i}] {e.niche} / {e.sub_niche} | mood={e.mood} | composition={e.composition}")
        print(f"       color_tone={e.color_tone}")
        print(f"       objects={e.objects}")
        print(f"       description: {e.description}")
    print("="*60 + "\n")
    # ───────────────────────────────────────────────────────────────────────

    return RAGResult(retrieved_patterns=entries)


# ── Quick test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    description = "A gaming montage video with intense action and crazy highlights"
    print(f"Video description: {description}\n")

    result = run_rag_agent(description)

    print("Retrieved thumbnail design examples:")
    for i, entry in enumerate(result.retrieved_patterns, 1):
        print(f"  {i}. [{entry.niche} / {entry.sub_niche}] mood={entry.mood}")
        print(f"     {entry.description}")
        print(f"     objects: {entry.objects}\n")