import sys
import base64
import os
from pathlib import Path

# Add project root to path so imports like `from models import ...` work
sys.path.append(str(Path(__file__).parent.parent))

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from models import VisionAnalysis

load_dotenv()


def _image_to_base64(image_path: str) -> str:
    """Read an image file and return it as a base64 string."""
    return base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")


def analyze_image(image_path: str) -> VisionAnalysis:
    """
    Send a reference thumbnail to Gemini Vision.
    Returns a VisionAnalysis with colors, layout, text style, emotion, objects, and description.
    """
    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL"),
        google_api_key=os.getenv("GEMINI_API_KEY"),
    ).with_structured_output(VisionAnalysis)

    image_data = _image_to_base64(image_path)

    message = HumanMessage(content=[
        {
            "type": "text",
            "text": (
                "You are analyzing a YouTube thumbnail. "
                "Extract the following from the image:\n"
                "- colors: dominant colors and contrast style\n"
                "- layout: how elements are arranged\n"
                "- text_style: font weight, size, placement\n"
                "- emotion: overall mood or energy\n"
                "- objects: list of visible objects or subjects\n"
                "- overall_description: one paragraph describing the full image"
            ),
        },
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
        },
    ])

    result = model.invoke([message])

    print("\n" + "="*60)
    print("DEBUG — Vision Analysis")
    print("="*60)
    print(f"  Image     : {image_path}")
    print(f"  Colors    : {result.colors}")
    print(f"  Layout    : {result.layout}")
    print(f"  Text style: {result.text_style}")
    print(f"  Emotion   : {result.emotion}")
    print(f"  Objects   : {result.objects}")
    print(f"  Overall   : {result.overall_description}")
    print("="*60 + "\n")

    return result


# ── Quick test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python3 agents/vision_agent.py <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]
    print(f"Analyzing: {image_path}\n")

    result = analyze_image(image_path)

    print(f"Colors:       {result.colors}")
    print(f"Layout:       {result.layout}")
    print(f"Text Style:   {result.text_style}")
    print(f"Emotion:      {result.emotion}")
    print(f"Objects:      {result.objects}")
    print(f"\nDescription:\n{result.overall_description}")