import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from langchain_core.messages import SystemMessage, HumanMessage
from models import SummaryReport, DesignBrief, FinalTitle
from models.schemas import ThumbnailStyle
from utils.llm import get_llm
from utils.styles import get_style_guide


SYSTEM_PROMPT = """You are a YouTube thumbnail design expert.
Given a video description, chosen style, approved title, and reference thumbnail analysis,
propose a detailed visual design brief for the thumbnail.
Be specific about colors, layout, fonts, background, and subject positioning."""




def _propose_design(
    video_description: str,
    style: ThumbnailStyle,
    title: FinalTitle,
    summary: SummaryReport,
    feedback: str = "",
) -> DesignBrief:
    """Ask the LLM to generate a design brief based on all context and optional feedback."""
    llm = get_llm(structured_output=DesignBrief, temperature=0.7)
    style_guide = get_style_guide(style)

    user_message = f"""Video description: {video_description}

Approved title: {title.title}

Chosen style: {style.value}
Design direction for this style: {style_guide['design']}

Reference thumbnail analysis:
- Colors: {summary.vision.colors}
- Layout: {summary.vision.layout}
- Text style: {summary.vision.text_style}
- Emotion: {summary.vision.emotion}
- Objects: {summary.vision.objects}
- Overall: {summary.vision.overall_description}

Retrieved SD style patterns: {summary.rag.retrieved_patterns}
"""

    if feedback:
        user_message += f"\nUser feedback on previous design: {feedback}. Apply this and propose a revised design."

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    return llm.invoke(messages)


def _display_design(design: DesignBrief):
    """Print the design brief in a readable format."""
    print("\nProposed design brief:\n")
    print(f"  Background:    {design.background}")
    print(f"  Color palette: {design.color_palette}")
    print(f"  Layout:        {design.layout}")
    print(f"  Font style:    {design.font_style}")
    print(f"  Emotion:       {design.emotion}")
    print(f"  Subject:       {design.subject}")


def run_design_agent(
    video_description: str,
    style: ThumbnailStyle,
    title: FinalTitle,
    summary: SummaryReport,
) -> DesignBrief:
    """
    Propose a design brief to the user and loop until they approve it.
    Returns the finalized DesignBrief.
    """
    feedback = ""

    while True:
        design = _propose_design(video_description, style, title, summary, feedback)

        _display_design(design)

        print("\nOptions:")
        print("  Type 'yes' to approve this design")
        print("  Type feedback to request changes")

        user_input = input("\nYour choice: ").strip().lower()

        if user_input == "yes":
            print("\nDesign approved!")
            return design

        else:
            feedback = user_input
            print("\nRevising design based on your feedback...")


# ── Quick test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from models import VisionAnalysis, RAGResult, SummaryReport

    # Show available styles
    print("Available styles:")
    for s in ThumbnailStyle:
        print(f"  - {s.value}")

    style_input = input("\nEnter style: ").strip()
    style = ThumbnailStyle(style_input)

    dummy_title = FinalTitle(title="One Day at Eibsee")

    dummy_summary = SummaryReport(
        vision=VisionAnalysis(
            colors="vibrant blues and greens, natural tones",
            layout="wide landscape, person small in frame",
            text_style="clean white text, bottom center",
            emotion="peaceful, adventurous, inspiring",
            objects=["lake", "mountains", "person", "trees"],
            overall_description="A travel thumbnail showing a beautiful alpine lake with dramatic mountain backdrop.",
        ),
        rag=RAGResult(
            retrieved_patterns=[
                "aerial drone shot perspective, exotic location, warm tones, sense of adventure",
                "dramatic wide landscape, golden hour lighting, vivid saturated colors",
                "candid travel moment, authentic emotion, beautiful natural background",
            ]
        ),
        summary_text="Peaceful travel thumbnail with natural alpine scenery.",
    )

    result = run_design_agent(
        video_description="One day trip to Eibsee lake in Germany",
        style=style,
        title=dummy_title,
        summary=dummy_summary,
    )

    print(f"\nFinal design:")
    _display_design(result)