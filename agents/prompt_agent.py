import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from langchain_core.messages import SystemMessage, HumanMessage
from models import FinalTitle, RAGResult, SDPrompt, VisionAnalysis
from models.schemas import ThumbnailDesign
from utils.llm import get_llm


SYSTEM_PROMPT = """You are an expert at writing Stable Diffusion XL prompts for YouTube thumbnails.

Translate the thumbnail design brief into an optimized SDXL prompt.

Rules:
- Positive prompt: natural descriptive language, vivid scene description, lighting, mood, composition
- Do NOT use SD 1.5 quality tags like "masterpiece", "best quality", "8k" — SDXL does not need them
- Include the title text in the prompt using: text "{title}", bold font, positioned as specified
- Negative prompt: things to avoid (blurry, bad anatomy, low quality, ugly, deformed, watermark)
- Keep positive prompt under 100 words
"""


def run_prompt_agent(
    video_description: str,
    title: FinalTitle,
    design: ThumbnailDesign,
    rag: RAGResult,
    vision: VisionAnalysis,
    llm_provider: str = "ollama",
) -> SDPrompt:

    llm = get_llm(structured_output=SDPrompt, temperature=0.5, provider=llm_provider)

    user_message = f"""Video description: {video_description}

Approved title (include this text in the image): {title.title}

Thumbnail design:
- Description  : {design.description}
- Background   : {design.background}
- Title font   : {design.title_font}
- Title position: {design.title_position}
- Theme        : {design.theme}

Reference thumbnail analysis:
- Colors  : {vision.colors}
- Layout  : {vision.layout}
- Emotion : {vision.emotion}
- Objects : {vision.objects}

Retrieved design examples (use as visual inspiration):
{chr(10).join(
    f"- {e.description} | mood: {e.mood} | composition: {e.composition} | colors: {e.color_tone}"
    for e in rag.retrieved_patterns
)}

Now write the Stable Diffusion positive and negative prompts.
"""

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    result = llm.invoke(messages)

    print("\n" + "="*60)
    print("DEBUG — SD Prompt")
    print("="*60)
    print(f"POSITIVE:\n{result.positive}")
    print(f"\nNEGATIVE:\n{result.negative}")
    print("="*60 + "\n")

    return result
