from models.schemas import ThumbnailStyle

# Each style has instructions for 3 things:
#   title     → how the title text should feel
#   design    → visual/layout direction for Design Agent
#   sd_prompt → SD keywords for Prompt Agent


STYLE_GUIDE = {
    ThumbnailStyle.BOLD: {
        "title":     "Short, punchy, maximum 4 words. Powerful and direct.",
        "design":    "Dark background, white or yellow text, thick black outline, maximum contrast, subject centered",
        "sd_prompt": "bold typography, high contrast, dark background, bright text, striking composition",
    },
    ThumbnailStyle.MINIMALIST: {
        "title":     "Clean and simple. One clear idea, no filler words.",
        "design":    "White or light background, one accent color, clean layout, lots of whitespace, small subtle text",
        "sd_prompt": "minimalist design, clean white background, simple composition, subtle colors, elegant layout",
    },
    ThumbnailStyle.CINEMATIC: {
        "title":     "Dramatic, mysterious, or epic phrasing. Feels like a movie.",
        "design":    "Dark moody background, dramatic side lighting, deep shadows, subject with intense expression, widescreen feel",
        "sd_prompt": "cinematic lighting, dramatic shadows, dark moody atmosphere, film grain, anamorphic lens flare, epic composition",
    },
    ThumbnailStyle.VIBRANT: {
        "title":     "Energetic and exciting. Use action words.",
        "design":    "Bright saturated background, multiple vivid colors, high energy composition, bold expressive subject",
        "sd_prompt": "vibrant saturated colors, high energy, bright background, vivid color palette, pop art feel, eye-catching",
    },
    ThumbnailStyle.NEON: {
        "title":     "Cool, futuristic, edgy. Works well for gaming or tech.",
        "design":    "Pure black background, glowing neon outlines, electric blue and pink accents, futuristic feel",
        "sd_prompt": "neon glow effect, dark background, electric blue and pink neon lights, cyberpunk aesthetic, glowing outlines",
    },
    ThumbnailStyle.RETRO: {
        "title":     "Nostalgic, warm, slightly playful. Classic feel.",
        "design":    "Warm vintage color palette, muted tones, aged texture, retro fonts, film-inspired look",
        "sd_prompt": "retro vintage aesthetic, warm muted tones, aged film look, nostalgic color grading, 80s or 90s style",
    },
    ThumbnailStyle.PROFESSIONAL: {
        "title":     "Clear, credible, informative. Speaks to the value of the video.",
        "design":    "Clean layout, corporate colors, polished lighting, subject in business attire or neutral setting",
        "sd_prompt": "professional clean design, corporate aesthetic, polished lighting, neutral background, high quality photo style",
    },
}


def get_style_guide(style: ThumbnailStyle) -> dict:
    """Return the style instructions for a given ThumbnailStyle."""
    return STYLE_GUIDE[style]