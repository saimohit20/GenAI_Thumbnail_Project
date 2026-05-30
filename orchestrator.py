import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from typing import TypedDict, Optional
from concurrent.futures import ThreadPoolExecutor

from langgraph.graph import StateGraph, START, END

from models.schemas import ThumbnailStyle
from models import (
    VisionAnalysis, RAGResult, SummaryReport,
    FinalTitle, DesignBrief, SDPrompt,
)
from agents.vision_agent import analyze_image
from agents.rag_agent import run_rag_agent
from agents.title_agent import run_title_agent
from agents.design_agent import run_design_agent
from agents.prompt_agent import run_prompt_agent
from sd.generator import generate_thumbnail


# ── Pipeline State ─────────────────────────────────────────────────────────
# This dictionary travels through every node in the graph.
# Each node reads from it and writes its output back into it.

class PipelineState(TypedDict):
    video_description: str
    style: ThumbnailStyle
    reference_image_path: Optional[str]

    vision_analysis: Optional[VisionAnalysis]
    rag_result: Optional[RAGResult]
    summary_report: Optional[SummaryReport]
    final_title: Optional[FinalTitle]
    design_brief: Optional[DesignBrief]
    sd_prompt: Optional[SDPrompt]
    output_image_path: Optional[str]


# ── Node 1: Analysis ───────────────────────────────────────────────────────
# Runs Vision Agent and RAG Agent in parallel, then stores both results.

def analysis_node(state: PipelineState) -> dict:
    print("\n── Running Vision + RAG analysis in parallel...")

    def run_vision():
        if state["reference_image_path"]:
            return analyze_image(state["reference_image_path"])
        # No image provided — return empty analysis
        return VisionAnalysis(
            colors="not provided",
            layout="not provided",
            text_style="not provided",
            emotion="not provided",
            objects=[],
            overall_description="No reference image was provided.",
        )

    def run_rag():
        return run_rag_agent(state["video_description"])

    with ThreadPoolExecutor(max_workers=2) as executor:
        vision_future = executor.submit(run_vision)
        rag_future = executor.submit(run_rag)

        vision_result = vision_future.result()
        rag_result = rag_future.result()

    return {
        "vision_analysis": vision_result,
        "rag_result": rag_result,
    }


# ── Node 2: Summary ────────────────────────────────────────────────────────
# Combines vision + RAG into a SummaryReport and prints it for the user.

def summary_node(state: PipelineState) -> dict:
    vision = state["vision_analysis"]
    rag = state["rag_result"]

    summary_text = f"""Reference thumbnail analysis:
  Colors:      {vision.colors}
  Layout:      {vision.layout}
  Emotion:     {vision.emotion}
  Objects:     {', '.join(vision.objects) if vision.objects else 'none'}
  Description: {vision.overall_description}

Retrieved SD patterns:
  {chr(10).join(f'  - {p}' for p in rag.retrieved_patterns)}"""

    report = SummaryReport(
        vision=vision,
        rag=rag,
        summary_text=summary_text,
    )

    print("\n── Summary Report ──────────────────────────────")
    print(summary_text)
    print("────────────────────────────────────────────────")

    return {"summary_report": report}


# ── Node 3: Title ──────────────────────────────────────────────────────────
# Runs the Title Agent — includes human-in-the-loop inside run_title_agent().

def title_node(state: PipelineState) -> dict:
    print("\n── Title Agent ─────────────────────────────────")

    final_title = run_title_agent(
        video_description=state["video_description"],
        style=state["style"],
        summary=state["summary_report"],
    )

    return {"final_title": final_title}


# ── Node 4: Design ─────────────────────────────────────────────────────────
# Runs the Design Agent — includes human-in-the-loop inside run_design_agent().

def design_node(state: PipelineState) -> dict:
    print("\n── Design Agent ────────────────────────────────")

    design_brief = run_design_agent(
        video_description=state["video_description"],
        style=state["style"],
        title=state["final_title"],
        summary=state["summary_report"],
    )

    return {"design_brief": design_brief}


# ── Node 5: Prompt ─────────────────────────────────────────────────────────
# Translates the approved design into a Stable Diffusion prompt.

def prompt_node(state: PipelineState) -> dict:
    print("\n── Prompt Agent ────────────────────────────────")

    sd_prompt = run_prompt_agent(
        title=state["final_title"],
        design=state["design_brief"],
        rag=state["rag_result"],
        style=state["style"],
    )

    print("\nGenerated SD Prompt:")
    print(f"  Positive: {sd_prompt.positive}")
    print(f"  Negative: {sd_prompt.negative}")

    return {"sd_prompt": sd_prompt}


# ── Node 6: Generate ──────────────────────────────────────────────────────
# Calls AUTOMATIC1111 with the SD prompt and saves the output image.

def generate_node(state: PipelineState) -> dict:
    print("\n── Stable Diffusion ────────────────────────────")

    sd_prompt = state["sd_prompt"]
    output_path = generate_thumbnail(
        positive_prompt=sd_prompt.positive,
        negative_prompt=sd_prompt.negative,
    )

    return {"output_image_path": str(output_path)}


# ── Build the Graph ────────────────────────────────────────────────────────

def build_pipeline():
    graph = StateGraph(PipelineState)

    graph.add_node("analysis", analysis_node)
    graph.add_node("summary", summary_node)
    graph.add_node("title", title_node)
    graph.add_node("design", design_node)
    graph.add_node("prompt", prompt_node)

    graph.add_edge(START, "analysis")
    graph.add_edge("analysis", "summary")
    graph.add_edge("summary", "title")
    graph.add_edge("title", "design")
    graph.add_node("generate", generate_node)

    graph.add_edge("design", "prompt")
    graph.add_edge("prompt", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


# ── Quick test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pipeline = build_pipeline()

    print("Available styles:")
    for s in ThumbnailStyle:
        print(f"  - {s.value}")

    style_input = input("\nEnter style: ").strip()
    description = input("Enter video description: ").strip()
    image_path = input("Enter reference image path (or press Enter to skip): ").strip()

    result = pipeline.invoke({
        "video_description": description,
        "style": ThumbnailStyle(style_input),
        "reference_image_path": image_path or None,
        "vision_analysis": None,
        "rag_result": None,
        "summary_report": None,
        "final_title": None,
        "design_brief": None,
        "sd_prompt": None,
        "output_image_path": None,
    })

    print("\n── Pipeline Complete ────────────────────────────")
    print(f"Title:     {result['final_title'].title}")
    print(f"Emotion:   {result['design_brief'].emotion}")
    print(f"Thumbnail: {result['output_image_path']}")