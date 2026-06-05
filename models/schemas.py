import ast
from pydantic import BaseModel, Field, field_validator
from typing import Optional
from enum import Enum


# ── Thumbnail Style ────────────────────────────────────────────────────────

class ThumbnailStyle(str, Enum):
    BOLD        = "Bold"
    MINIMALIST  = "Minimalist"
    CINEMATIC   = "Cinematic"
    VIBRANT     = "Vibrant"
    NEON        = "Neon"
    RETRO       = "Retro"
    PROFESSIONAL = "Professional"



# ── 1. User Input ──────────────────────────────────────────────────────────
# What the user provides at the start

class VideoInput(BaseModel):
    description: str = Field(description="What the video is about")
    style: ThumbnailStyle = Field(description="Visual style preset chosen by the user")
    reference_image_path: Optional[str] = Field(default=None, description="Path to uploaded reference thumbnail")


# ── 2. Vision Analysis ─────────────────────────────────────────────────────
# Output of the Vision Analysis Agent after reading the reference thumbnail

class VisionAnalysis(BaseModel):
    colors: str = Field(description="Dominant colors and contrast style, e.g. 'dark background, bright red and yellow text'")
    layout: str = Field(description="How elements are arranged, e.g. 'person on left, text on right, bold overlay'")
    text_style: str = Field(description="Font weight, size, placement, e.g. 'large bold white text, top center'")
    emotion: str = Field(description="Overall mood or energy, e.g. 'high energy, dramatic, exciting'")
    objects: list[str] = Field(description="Objects visible in the image, e.g. ['person', 'laptop', 'fire explosion']")
    overall_description: str = Field(description="One paragraph describing the full image as a whole")

    @field_validator("objects", mode="before")
    @classmethod
    def parse_objects(cls, v):
        if isinstance(v, list):
            return v
        try:
            parsed = ast.literal_eval(v)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
        return [item.strip() for item in str(v).strip("[]").split(",") if item.strip()]


# ── 3. RAG Retrieval ───────────────────────────────────────────────────────
# Output of the RAG Agent — retrieved thumbnail design examples from knowledge base

class RetrievedEntry(BaseModel):
    description: str
    niche: str
    sub_niche: str
    mood: str
    composition: str
    color_tone: str
    objects: list[str]

class RAGResult(BaseModel):
    retrieved_patterns: list[RetrievedEntry] = Field(description="Top matching thumbnail design examples from the knowledge base")


# ── 4. Summary Report ─────────────────────────────────────────────────────
# Combined output shown to user after Vision + RAG run in parallel

class SummaryReport(BaseModel):
    vision: VisionAnalysis
    rag: RAGResult
    summary_text: str = Field(description="Human-readable summary of what was observed from the reference image and retrieved patterns")


# ── 5. Title Proposal ─────────────────────────────────────────────────────
# Output of Title Agent in each loop iteration

class TitleProposal(BaseModel):
    titles: list[str] = Field(description="3 to 5 title options for the thumbnail")


# ── 6. Final Title ────────────────────────────────────────────────────────
# After user approves one title

class FinalTitle(BaseModel):
    title: str = Field(description="The approved thumbnail title")


# ── 7. Thumbnail Design ───────────────────────────────────────────────────
# Output of Design Agent — simple readable fields shown to user

class ThumbnailDesign(BaseModel):
    title:          str = Field(description="The approved thumbnail title")
    description:    str = Field(description="One sentence plain English summary of what the thumbnail will look like")
    background:     str = Field(description="What objects and scene are in the background, e.g. 'Eibsee lake, snow-capped Alps, golden sunset'")
    title_font:     str = Field(description="Font style in simple terms, e.g. 'Bold white with black outline'")
    title_position: str = Field(description="Where the title sits, e.g. 'Top left', 'Bottom center'")
    theme:          str = Field(description="Overall visual mood, e.g. 'Epic, adventurous, warm golden tones'")


# ── 8. SD Prompt ──────────────────────────────────────────────────────────
# Final output of Prompt Agent — ready to send to Stable Diffusion

class SDPrompt(BaseModel):
    positive: str = Field(description="Stable Diffusion positive prompt")
    negative: str = Field(description="Stable Diffusion negative prompt — what to avoid")
