import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from knowledge_base.rag_store import retrieve
from models import RAGResult


def run_rag_agent(video_description: str) -> RAGResult:
    """
    Query the RAG store with the video description.
    Returns the top 3 most relevant SD prompt patterns.
    """
    patterns = retrieve(query=video_description, top_k=3)
    return RAGResult(retrieved_patterns=patterns)


# ── Quick test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    description = "A gaming montage video with intense action and crazy highlights"
    print(f"Video description: {description}\n")

    result = run_rag_agent(description)

    print("Retrieved SD prompt patterns:")
    for i, pattern in enumerate(result.retrieved_patterns, 1):
        print(f"  {i}. {pattern}")