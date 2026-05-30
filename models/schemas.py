from pydantic import BaseModel, Field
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


# ── 3. RAG Retrieval ───────────────────────────────────────────────────────
# Output of the RAG Agent — retrieved SD prompt patterns from knowledge base

class RAGResult(BaseModel):
    retrieved_patterns: list[str] = Field(description="List of relevant Stable Diffusion prompt patterns retrieved from the knowledge base")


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


# ── 7. Design Brief ───────────────────────────────────────────────────────
# Output of Design Agent after user approves the design

class DesignBrief(BaseModel):
    background: str = Field(description="Background style, e.g. 'dark gradient, cinematic'")
    color_palette: str = Field(description="Main colors to use, e.g. 'deep blue, gold, white'")
    layout: str = Field(description="Placement of subject and text, e.g. 'person center-left, text top right'")
    font_style: str = Field(description="Text style for the title, e.g. 'bold white with black outline'")
    emotion: str = Field(description="Target mood, e.g. 'dramatic, urgent, exciting'")
    subject: str = Field(description="Main visual subject, e.g. 'young man with shocked expression'")


# ── 8. SD Prompt ──────────────────────────────────────────────────────────
# Final output of Prompt Agent — ready to send to Stable Diffusion

class SDPrompt(BaseModel):
    positive: str = Field(description="Stable Diffusion positive prompt")
    negative: str = Field(description="Stable Diffusion negative prompt — what to avoid")
