import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from langchain_core.messages import SystemMessage, HumanMessage
from models import DesignBrief, FinalTitle, RAGResult, SDPrompt
from models.schemas import ThumbnailStyle
from utils.llm import get_llm
from utils.styles import get_style_guide


SYSTEM_PROMPT = """You are an expert at writing Stable Diffusion prompts for YouTube thumbnails.

Your job is to translate a human-readable design brief into an optimized Stable Diffusion prompt.

Rules:
- Positive prompt: comma-separated SD keywords, technical quality tags, style descriptors
- Negative prompt: things to avoid (blurry, text, watermark, bad anatomy, low quality, etc.)
- Do NOT include actual title text in the prompt — SD cannot render readable text well
- Keep positive prompt under 100 words
"""


def run_prompt_agent(
    title: FinalTitle,
    design: DesignBrief,
    rag: RAGResult,
    style: ThumbnailStyle,
) -> SDPrompt:
    """
    Translate the approved design brief into a Stable Diffusion prompt.
    Returns SDPrompt with positive and negative prompts.
    """
    llm = get_llm(structured_output=SDPrompt, temperature=0.5)
    style_guide = get_style_guide(style)

    user_message = f"""Approved title (for context only, do not include in prompt): {title.title}

Design brief:
- Background: {design.background}
- Color palette: {design.color_palette}
- Layout: {design.layout}
- Font style: {design.font_style}
- Emotion: {design.emotion}
- Subject: {design.subject}

Style: {style.value}
SD keywords for this style: {style_guide['sd_prompt']}

Retrieved SD prompt patterns (use these as inspiration):
{chr(10).join(f'- {p}' for p in rag.retrieved_patterns)}

Now write the final Stable Diffusion positive and negative prompts.
"""

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    return llm.invoke(messages)


# ── Quick test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from models import VisionAnalysis, SummaryReport

    style = ThumbnailStyle.VIBRANT

    dummy_title = FinalTitle(title="One Day at Eibsee")

    dummy_design = DesignBrief(
        background="Golden hour sky with mountain silhouette in the background",
        color_palette="Deep blue, warm gold, crisp white",
        layout="Person standing center-right, title text area on left",
        font_style="Clean white bold text, minimal shadow",
        emotion="Peaceful, adventurous, inspiring",
        subject="Young person standing at lakeside with arms open wide, looking at mountains",
    )

    dummy_rag = RAGResult(
        retrieved_patterns=[
            "aerial drone shot perspective, exotic location, warm tones, sense of adventure",
            "dramatic wide landscape, golden hour lighting, vivid saturated colors",
            "candid travel moment, authentic emotion, beautiful natural background",
        ]
    )

    result = run_prompt_agent(
        title=dummy_title,
        design=dummy_design,
        rag=dummy_rag,
        style=style,
    )

    print("POSITIVE PROMPT:")
    print(result.positive)
    print("\nNEGATIVE PROMPT:")
    print(result.negative)