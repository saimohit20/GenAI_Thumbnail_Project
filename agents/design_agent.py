import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from langchain_core.messages import SystemMessage, HumanMessage
from models import SummaryReport, FinalTitle
from models.schemas import ThumbnailDesign
from utils.llm import get_llm


SYSTEM_PROMPT = """You are a YouTube thumbnail design expert.
Given a video description, approved title, and reference analysis, propose a simple thumbnail design.
Keep every field short and clear — one line each. No jargon. Write for a YouTube creator, not a designer."""


def _propose_design(
    video_description: str,
    title: FinalTitle,
    summary: SummaryReport,
    feedback: str = "",
    llm_provider: str = "ollama",
) -> ThumbnailDesign:

    llm = get_llm(structured_output=ThumbnailDesign, temperature=0.7, provider=llm_provider)

    user_message = f"""Video description: {video_description}
Approved title: {title.title}

Reference thumbnail:
- Colors: {summary.vision.colors}
- Layout: {summary.vision.layout}
- Emotion: {summary.vision.emotion}
- Objects: {summary.vision.objects}

Retrieved design examples:
{chr(10).join(
    f"- {e.description} | mood: {e.mood} | composition: {e.composition}"
    for e in summary.rag.retrieved_patterns
)}
"""

    if feedback:
        user_message += f"\nUser feedback: {feedback}. Apply this and revise the design."

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    llm_result = llm.invoke(messages)

    # Inject the approved title — don't ask LLM to generate it
    result = ThumbnailDesign(
        title=title.title,
        description=llm_result.description,
        background=llm_result.background,
        title_font=llm_result.title_font,
        title_position=llm_result.title_position,
        theme=llm_result.theme,
    )

    print("\n" + "="*60)
    print("DEBUG — Design Agent Response")
    print("="*60)
    print(f"  Title          : {result.title}")
    print(f"  Description    : {result.description}")
    print(f"  Background     : {result.background}")
    print(f"  Title font     : {result.title_font}")
    print(f"  Title position : {result.title_position}")
    print(f"  Theme          : {result.theme}")
    print("="*60 + "\n")

    return result
