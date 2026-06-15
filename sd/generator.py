import sys
import base64
import requests
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))

from dotenv import load_dotenv
import os

load_dotenv()

# Output folder — generated thumbnails saved here
OUTPUT_DIR = Path(__file__).parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)



def generate_thumbnail(positive_prompt: str, negative_prompt: str, model_name: str = None) -> Path:
    """
    Send a prompt to AUTOMATIC1111 Stable Diffusion API.
    Saves the generated image to outputs/ and returns the file path.
    """
    sd_url = os.getenv("SD_API_URL", "http://localhost:7860")
    sd_model = model_name or os.getenv("SD_MODEL", "sd_xl_base_1.0.safetensors")

    payload = {
        "prompt": positive_prompt,
        "negative_prompt": negative_prompt,
        "width": 1280,
        "height": 720,
        "steps": 25,
        "cfg_scale": 6,
        "sampler_name": "DPM++ 2M Karras",
        "override_settings": {
            "sd_model_checkpoint": sd_model,
        },
    }

    print(f"\nSending prompt to Stable Diffusion at {sd_url}...")

    response = requests.post(
        url=f"{sd_url}/sdapi/v1/txt2img",
        json=payload,
        timeout=120,
    )

    response.raise_for_status()

    # AUTOMATIC1111 returns image as base64 string
    image_base64 = response.json()["images"][0]
    image_bytes = base64.b64decode(image_base64)

    # Save with timestamp so files don't overwrite each other
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = OUTPUT_DIR / f"thumbnail_{timestamp}.png"
    output_path.write_bytes(image_bytes)

    print(f"Thumbnail saved to: {output_path}")
    return output_path


# ── Quick test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    positive = (
        "young person at alpine lakeside, arms open wide, golden hour lighting, "
        "mountain silhouette, deep blue and gold tones, vivid saturated colors, "
        "wide landscape, adventurous mood, cinematic composition, 8k, masterpiece"
    )
    negative = (
        "blurry, text, watermark, logo, low quality, bad anatomy, "
        "extra limbs, cartoon, anime, ugly, deformed"
    )

    output = generate_thumbnail(positive, negative)
    print(f"\nDone! Image saved at: {output}")