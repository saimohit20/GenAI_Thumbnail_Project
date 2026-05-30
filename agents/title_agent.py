import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from langchain_core.messages import SystemMessage, HumanMessage
from models import SummaryReport, TitleProposal, FinalTitle
from models.schemas import ThumbnailStyle
from utils.llm import get_llm
from utils.styles import get_style_guide


SYSTEM_PROMPT = """You are a YouTube thumbnail title expert.
Given a video description, a chosen visual style, and a reference thumbnail analysis, suggest compelling title options.
Titles must be short (max 5 words), punchy, and work visually on a thumbnail.
Return exactly 4 title options."""


def _propose_titles(
    video_description: str,
    style: ThumbnailStyle,
    summary: SummaryReport,
    previous_titles: list[str] = [],
    feedback: str = "",
) -> TitleProposal:
    """Ask the LLM to generate 4 title options based on context and optional user feedback."""
    llm = get_llm(structured_output=TitleProposal, temperature=0.9)
    style_guide = get_style_guide(style)

    user_message = f"""Video description: {video_description}

Chosen style: {style.value}
Title tone for this style: {style_guide['title']}

Reference thumbnail:
- Colors: {summary.vision.colors}
- Emotion: {summary.vision.emotion}
- Objects: {summary.vision.objects}

Retrieved style patterns: {summary.rag.retrieved_patterns}
"""

    if previous_titles:
        user_message += f"\nPrevious titles shown to user (DO NOT repeat these): {previous_titles}"

    if feedback:
        user_message += f"\nUser feedback: {feedback}. Apply this feedback and generate 4 completely new titles."

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    return llm.invoke(messages)


def run_title_agent(video_description: str, style: ThumbnailStyle, summary: SummaryReport) -> FinalTitle:
    """
    Propose titles to the user and loop until they approve one.
    Returns FinalTitle with the chosen title.
    """
    feedback = ""
    all_previous_titles = []

    while True:
        proposal = _propose_titles(video_description, style, summary, all_previous_titles, feedback)
        all_previous_titles.extend(proposal.titles)

        # Show titles to user
        print("\nHere are your title options:\n")
        for i, title in enumerate(proposal.titles, 1):
            print(f"  {i}. {title}")

        print("\nOptions:")
        print("  Enter a number (1-4) to pick a title")
        print("  Type feedback to get new suggestions")
        print("  Type 'custom' to write your own title")

        user_input = input("\nYour choice: ").strip()

        # User picked a number
        if user_input.isdigit():
            index = int(user_input) - 1
            if 0 <= index < len(proposal.titles):
                chosen = proposal.titles[index]
                print(f"\nTitle confirmed: '{chosen}'")
                return FinalTitle(title=chosen)

        # User wants to write their own
        elif user_input.lower() == "custom":
            custom = input("Enter your title: ").strip()
            print(f"\nTitle confirmed: '{custom}'")
            return FinalTitle(title=custom)

        # User gave feedback — regenerate
        else:
            feedback = user_input
            print("\nGenerating new titles based on your feedback...")


# ── Quick test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from models import VisionAnalysis, RAGResult, SummaryReport

    # Show available styles
    print("Available styles:")
    for s in ThumbnailStyle:
        print(f"  - {s.value}")

    style_input = input("\nEnter style: ").strip()
    style = ThumbnailStyle(style_input)

    # Dummy data to simulate what Vision + RAG agents would return
    dummy_summary = SummaryReport(
        vision=VisionAnalysis(
            colors="dark background, bright red and yellow text",
            layout="person center-left, text on right",
            text_style="large bold white with black outline",
            emotion="high energy, dramatic",
            objects=["person", "explosion", "car"],
            overall_description="A high-energy action thumbnail with dramatic lighting.",
        ),
        rag=RAGResult(
            retrieved_patterns=[
                "dramatic neon lighting, intense character expression, motion blur",
                "explosive energy, dynamic pose, fire and sparks",
                "face taking up 60 percent of frame, strong emotional expression",
            ]
        ),
        summary_text="High-energy gaming thumbnail with dramatic lighting and bold text.",
    )

    result = run_title_agent(
        video_description="A gaming montage with insane highlights and clutch moments",
        style=style,
        summary=dummy_summary,
    )

    print(f"\nFinal title: {result.title}")