import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from langchain_core.messages import SystemMessage, HumanMessage
from models import SummaryReport, TitleProposal, FinalTitle
from utils.llm import get_llm


SYSTEM_PROMPT = """You are a YouTube thumbnail title expert.
Given a video description and a reference thumbnail analysis, suggest compelling title options.
Titles must be short (max 5 words), punchy, and work visually on a thumbnail.
Return exactly 5 title options."""


def _propose_titles(
    video_description: str,
    summary: SummaryReport,
    previous_titles: list[str] = [],
    feedback: str = "",
    llm_provider: str = "ollama",
) -> TitleProposal:
    """Ask the LLM to generate 5 title options based on context and optional user feedback."""

    # ── Debug: log context to console ──────────────────────────────────────
    print("\n" + "="*60)
    print("DEBUG — Title Agent Context")
    print("="*60)
    print(f"Video description : {video_description}")
    print(f"Feedback          : {feedback or 'none'}")
    print("\n── Vision Analysis ──")
    print(f"  Colors   : {summary.vision.colors}")
    print(f"  Layout   : {summary.vision.layout}")
    print(f"  Emotion  : {summary.vision.emotion}")
    print(f"  Objects  : {summary.vision.objects}")
    print(f"  Overall  : {summary.vision.overall_description}")
    print("\n── RAG Retrieved Chunks ──")
    for i, entry in enumerate(summary.rag.retrieved_patterns, 1):
        print(f"  [{i}] niche={entry.niche} | sub={entry.sub_niche} | mood={entry.mood}")
        print(f"       composition={entry.composition} | colors={entry.color_tone}")
        print(f"       objects={entry.objects}")
        print(f"       description: {entry.description}")
    print("="*60 + "\n")
    # ───────────────────────────────────────────────────────────────────────

    llm = get_llm(structured_output=TitleProposal, temperature=0.9, provider=llm_provider)

    user_message = f"""Video description: {video_description}

Reference thumbnail:
- Colors: {summary.vision.colors}
- Emotion: {summary.vision.emotion}
- Objects: {summary.vision.objects}

Retrieved design examples:
{chr(10).join(
    f"- {e.description} | mood: {e.mood} | niche: {e.niche}"
    for e in summary.rag.retrieved_patterns
)}
"""

    if previous_titles:
        user_message += f"\nPrevious titles shown to user (DO NOT repeat these): {previous_titles}"

    if feedback:
        user_message += f"\nUser feedback: {feedback}. Apply this feedback and generate 5 completely new titles."

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    result = llm.invoke(messages)

    print("\n" + "="*60)
    print("DEBUG — Title Agent Response")
    print("="*60)
    for i, title in enumerate(result.titles, 1):
        print(f"  {i}. {title}")
    print("="*60 + "\n")

    return result


def run_title_agent(video_description: str, summary: SummaryReport) -> FinalTitle:
    """
    Propose titles to the user and loop until they approve one.
    Returns FinalTitle with the chosen title.
    """
    feedback = ""
    all_previous_titles = []

    while True:
        proposal = _propose_titles(video_description, summary, all_previous_titles, feedback)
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
    from models import VisionAnalysis, SummaryReport
    from models.schemas import RetrievedEntry, RAGResult

    dummy_summary = SummaryReport(
        vision=VisionAnalysis(
            colors="dark background, bright red and yellow text",
            layout="person center-left, text on right",
            text_style="large bold white with black outline",
            emotion="high energy, dramatic",
            objects=["person", "explosion", "car"],
            overall_description="A high-energy action thumbnail with dramatic lighting.",
        ),
        rag=RAGResult(retrieved_patterns=[
            RetrievedEntry(
                description="intense gamer face, dark neon room, keyboard glow",
                niche="gaming", sub_niche="fps-shooter", mood="intense",
                composition="face-dominant", color_tone="dark-neon",
                objects=["gamer", "keyboard", "monitor"],
            ),
        ]),
        summary_text="High-energy gaming thumbnail.",
    )

    result = run_title_agent(
        video_description="A gaming montage with insane highlights and clutch moments",
        summary=dummy_summary,
    )

    print(f"\nFinal title: {result.title}")