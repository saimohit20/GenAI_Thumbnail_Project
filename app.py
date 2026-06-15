import sys
import tempfile
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from models import VisionAnalysis, RAGResult, SummaryReport, FinalTitle
from models.schemas import ThumbnailDesign
from agents.vision_agent import analyze_image
from agents.rag_agent import run_rag_agent
from agents.title_agent import _propose_titles
from agents.design_agent import _propose_design
from agents.prompt_agent import run_prompt_agent
from sd.generator import generate_thumbnail


# ── Page config ────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Thumbnail Generator",
    page_icon="🎬",
    layout="centered",
    initial_sidebar_state="expanded",
)


# ── Global CSS ─────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Hide default streamlit chrome */
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
    header    { visibility: hidden; }

    /* Step progress bar */
    .steps-wrapper {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0;
        margin: 1.5rem 0 2rem 0;
    }
    .step-block {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 6px;
    }
    .step-circle {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 13px;
        font-weight: 700;
    }
    .step-circle.done    { background: #FF4B4B; color: white; }
    .step-circle.active  { background: #FF4B4B; color: white;
                           box-shadow: 0 0 0 3px rgba(255,75,75,0.3); }
    .step-circle.pending { background: #2A2D35; color: #666; }
    .step-label {
        font-size: 11px;
        white-space: nowrap;
    }
    .step-label.active  { color: #FF4B4B; font-weight: 600; }
    .step-label.pending { color: #555; }
    .step-label.done    { color: #aaa; }
    .step-line {
        width: 40px;
        height: 2px;
        margin-bottom: 18px;
    }
    .step-line.done    { background: #FF4B4B; }
    .step-line.pending { background: #2A2D35; }

    /* Pipeline preview cards */
    .pipeline-card {
        background: #1A1D23;
        border: 1px solid #2A2D35;
        border-radius: 12px;
        padding: 1.2rem 0.8rem;
        text-align: center;
    }
    .pipeline-icon { font-size: 28px; margin-bottom: 8px; }
    .pipeline-label { font-size: 13px; color: #aaa; }

    /* CTA button override */
    div[data-testid="stButton"] > button[kind="primary"] {
        background: #FF4B4B;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2.5rem;
        font-size: 16px;
        font-weight: 600;
        white-space: nowrap;
    }
    div[data-testid="stButton"] > button[kind="primary"]:hover {
        background: #e03e3e;
    }
    div[data-testid="stButton"] > button {
        white-space: nowrap;
    }
</style>
""", unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────────────────

def init_state():
    defaults = {
        "stage": "welcome",
        "video_description": "",
        "reference_image_path": None,
        "vision_analysis": None,
        "rag_result": None,
        "summary_report": None,
        "title_proposal": None,
        "all_previous_titles": [],
        "final_title": None,
        "design_brief": None,
        "sd_prompt": None,
        "output_image_path": None,
        "llm_provider": "ollama",
        "vision_provider": "ollama",
        "image_model": "sd_xl_base_1.0.safetensors",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def show_sidebar():
    with st.sidebar:
        st.markdown("### ⚙️ Model Config")
        st.divider()

        llm_choice = st.selectbox(
            "LLM Model",
            options=["Qwen (Local)", "Gemini"],
            index=0,
        )
        st.session_state.llm_provider = "ollama" if llm_choice == "Qwen (Local)" else "gemini"

        st.divider()

        vision_choice = st.selectbox(
            "Vision Analysis",
            options=["Qwen-VL (Local)", "Gemini Vision"],
            index=0,
        )
        st.session_state.vision_provider = "ollama" if vision_choice == "Qwen-VL (Local)" else "gemini"

        st.divider()

        image_choice = st.selectbox(
            "Image Generation",
            options=["SDXL", "SD 1.5"],
            index=0,
        )
        st.session_state.image_model = (
            "sd_xl_base_1.0.safetensors" if image_choice == "SDXL"
            else "v1-5-pruned-emaonly.safetensors"
        )


# ── Progress bar ───────────────────────────────────────────────────────────

STEPS = ["Welcome", "Describe", "Reference", "Titles", "Design", "Done"]
STAGE_INDEX = {
    "welcome":     0,
    "description": 1,
    "reference":   2,
    "title":       3,
    "design":      4,
    "done":        5,
}

def show_progress():
    current = STAGE_INDEX.get(st.session_state.stage, 0)

    html = '<div class="steps-wrapper">'
    for i, label in enumerate(STEPS):
        if i < current:
            circle_cls = "done"
            label_cls  = "done"
            icon = "✓"
        elif i == current:
            circle_cls = "active"
            label_cls  = "active"
            icon = str(i + 1)
        else:
            circle_cls = "pending"
            label_cls  = "pending"
            icon = str(i + 1)

        html += f"""
        <div class="step-block">
            <div class="step-circle {circle_cls}">{icon}</div>
            <div class="step-label {label_cls}">{label}</div>
        </div>"""

        if i < len(STEPS) - 1:
            line_cls = "done" if i < current else "pending"
            html += f'<div class="step-line {line_cls}"></div>'

    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


# ── Step 1: Welcome ────────────────────────────────────────────────────────

def show_welcome():
    st.markdown("<br>", unsafe_allow_html=True)

    # Hero
    st.markdown("""
        <div style="text-align:center; padding: 2rem 0 1rem 0;">
            <div style="font-size: 56px; margin-bottom: 16px;">🎬</div>
            <h1 style="font-size: 2.4rem; font-weight: 800; margin-bottom: 8px;">
                AI Thumbnail Generator
            </h1>
            <p style="font-size: 1.1rem; color: #aaa; max-width: 480px; margin: 0 auto 2rem auto;">
                Describe your video, pick a style, and let AI generate a
                professional YouTube thumbnail in minutes.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Pipeline preview
    col1, col2, col3, col4 = st.columns(4)
    cards = [
        ("✍️", "Describe",   "Tell us what your video is about"),
        ("🖼️", "Reference",  "Optionally upload a thumbnail for inspiration"),
        ("📝", "Titles",     "AI suggests 5 title options for you"),
        ("🎨", "Generate",   "Get your thumbnail in seconds"),
    ]
    for col, (icon, label, desc) in zip([col1, col2, col3, col4], cards):
        with col:
            st.markdown(f"""
                <div class="pipeline-card">
                    <div class="pipeline-icon">{icon}</div>
                    <div style="font-weight:600; margin-bottom:4px;">{label}</div>
                    <div class="pipeline-label">{desc}</div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # CTA
    col_l, col_btn, col_r = st.columns([2, 2, 2])
    with col_btn:
        if st.button("Let's Get Started →", type="primary", use_container_width=True):
            st.session_state.stage = "description"
            st.rerun()


# ── Step 2: Description ───────────────────────────────────────────────────

EXAMPLES = [
    ("🏔️", "Travel vlog",      "A solo trip to Eibsee lake in Bavaria, Germany, exploring the Alps with stunning views"),
    ("🎮", "Gaming highlights", "Epic Fortnite montage with crazy clutch plays, high kill games and insane edits"),
    ("🍕", "Cooking tutorial",  "How to make authentic Neapolitan pizza from scratch at home with a wood fired oven"),
]

def show_description():
    st.markdown("### ✍️ What is your video about?")
    st.markdown("<p style='color:#aaa; margin-bottom:1.5rem;'>Give a clear description — the more detail, the better the thumbnail.</p>", unsafe_allow_html=True)

    # Pre-fill if an example was clicked
    prefill = st.session_state.get("_desc_prefill", "")

    description = st.text_area(
        label="Video description",
        value=prefill,
        placeholder="e.g. A solo hiking trip to the Alps with breathtaking lake views and a German flag at the summit...",
        height=130,
        label_visibility="collapsed",
    )

    # Character count
    char_count = len(description)
    count_color = "#FF4B4B" if char_count < 20 else "#aaa"
    st.markdown(f"<p style='text-align:right; color:{count_color}; font-size:12px; margin-top:-10px;'>{char_count} characters</p>", unsafe_allow_html=True)

    # Example chips
    st.markdown("<p style='color:#888; font-size:13px; margin-top:0.5rem;'>✨ Try an example:</p>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    for col, (icon, label, text) in zip([col1, col2, col3], EXAMPLES):
        with col:
            st.markdown(f"""
                <div style="background:#1A1D23; border:1px solid #2A2D35; border-radius:10px;
                            padding:0.7rem; text-align:center; margin-bottom:4px;">
                    <div style="font-size:20px;">{icon}</div>
                    <div style="font-size:12px; font-weight:600; margin-top:4px;">{label}</div>
                </div>
            """, unsafe_allow_html=True)
            if st.button(f"Use this", key=f"ex_{label}", use_container_width=True):
                st.session_state["_desc_prefill"] = text
                st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    col_back, col_spacer, col_next = st.columns([1, 3, 1])
    with col_back:
        if st.button("← Back", use_container_width=True):
            st.session_state.stage = "welcome"
            st.rerun()
    with col_next:
        if st.button("Next →", type="primary", disabled=len(description.strip()) < 10, use_container_width=True):
            st.session_state.video_description = description.strip()
            st.session_state["_desc_prefill"] = ""
            st.session_state.stage = "reference"
            st.rerun()

def show_reference():
    st.markdown("### 🖼️ Add a reference thumbnail")
    st.markdown("<p style='color:#aaa; margin-bottom:1.5rem;'>Upload a thumbnail you like — the AI will use it as visual inspiration. This is optional.</p>", unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop your reference image here",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded:
        st.image(uploaded, caption="Reference thumbnail", width="stretch")

    st.markdown("<br>", unsafe_allow_html=True)

    col_back, col_skip, col_next = st.columns([1, 1, 1])
    with col_back:
        if st.button("← Back", key="ref_back", use_container_width=True):
            st.session_state.stage = "description"
            st.rerun()
    with col_skip:
        if st.button("Skip →", key="ref_skip", use_container_width=True):
            st.session_state.reference_image_path = None
            _run_analysis()
    with col_next:
        if st.button("Next →", key="ref_next", type="primary",
                     disabled=uploaded is None, use_container_width=True):
            suffix = Path(uploaded.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getvalue())
                st.session_state.reference_image_path = tmp.name
            _run_analysis()


def _run_analysis():
    # Read session state before entering threads — st.session_state is not thread-safe
    image_path       = st.session_state.reference_image_path
    description      = st.session_state.video_description
    vision_provider  = st.session_state.vision_provider

    with st.spinner("Analyzing reference and retrieving design patterns..."):
        if image_path:
            vision_result = analyze_image(image_path, vision_provider=vision_provider)
        else:
            print("\n" + "="*60)
            print("DEBUG — Vision Analysis")
            print("="*60)
            print("  No reference image provided — skipped")
            print("="*60 + "\n")
            vision_result = VisionAnalysis(
                colors="not provided", layout="not provided",
                text_style="not provided", emotion="not provided",
                objects=[], overall_description="No reference image provided.",
            )

        rag_result = run_rag_agent(description)

    st.session_state.vision_analysis = vision_result
    st.session_state.rag_result      = rag_result
    st.session_state.summary_report  = SummaryReport(
        vision=vision_result, rag=rag_result, summary_text="",
    )
    st.session_state.stage = "title"
    st.rerun()

def show_title():
    st.markdown("### 📝 Pick a title for your thumbnail")
    st.markdown("<p style='color:#aaa; margin-bottom:1.5rem;'>Select one of the AI-generated titles below. Not happy? Give feedback and regenerate (max 3 times).</p>", unsafe_allow_html=True)

    # Generate titles on first entry
    if st.session_state.title_proposal is None:
        with st.spinner("Generating title options..."):
            st.session_state.title_proposal = _propose_titles(
                video_description=st.session_state.video_description,
                summary=st.session_state.summary_report,
                previous_titles=[],
                feedback="",
                llm_provider=st.session_state.llm_provider,
            )
        st.session_state.all_previous_titles = []
        st.session_state["_regen_count"] = 0
        st.session_state["_selected_title"] = None

    regen_count = st.session_state.get("_regen_count", 0)

    selected = st.radio(
        "Choose a title:",
        options=st.session_state.title_proposal.titles,
        index=None,
        label_visibility="collapsed",
    )
    if selected:
        st.session_state["_selected_title"] = selected

    st.markdown("<br>", unsafe_allow_html=True)

    # Regenerate section
    if regen_count < 3:
        feedback = st.text_input(
            "Not satisfied? Give feedback to regenerate:",
            placeholder="e.g. make it shorter, more dramatic, add a number...",
            key="title_feedback",
        )
        regen_label = f"🔄 Regenerate ({3 - regen_count} left)"
        if st.button(regen_label, disabled=not feedback):
            with st.spinner("Generating new titles..."):
                previous = st.session_state.all_previous_titles + st.session_state.title_proposal.titles
                st.session_state.all_previous_titles = previous
                st.session_state.title_proposal = _propose_titles(
                    video_description=st.session_state.video_description,
                    summary=st.session_state.summary_report,
                    previous_titles=previous,
                    feedback=feedback,
                    llm_provider=st.session_state.llm_provider,
                )
                st.session_state["_regen_count"] = regen_count + 1
                st.session_state["_selected_title"] = None
            st.rerun()
    else:
        st.warning("Maximum regenerations reached. Please select one of the titles above.")

    st.markdown("<br>", unsafe_allow_html=True)

    col_back, col_spacer, col_next = st.columns([1, 3, 1])
    with col_back:
        if st.button("← Back", key="title_back", use_container_width=True):
            st.session_state.title_proposal = None
            st.session_state["_selected_title"] = None
            st.session_state.stage = "reference"
            st.rerun()
    with col_next:
        if st.button("Next →", key="title_next", type="primary",
                     disabled=selected is None, use_container_width=True):
            st.session_state.final_title = FinalTitle(title=selected)
            st.session_state.stage = "design"
            st.rerun()

def show_design():
    st.markdown("### 🎨 Your Design Plan")
    st.markdown("<p style='color:#aaa; margin-bottom:1.5rem;'>Review the AI-proposed design. Approve it or request changes.</p>", unsafe_allow_html=True)

    # Generate design on first entry
    if st.session_state.design_brief is None:
        with st.spinner("Generating design plan..."):
            st.session_state.design_brief = _propose_design(
                video_description=st.session_state.video_description,
                title=st.session_state.final_title,
                summary=st.session_state.summary_report,
                llm_provider=st.session_state.llm_provider,
            )
        st.session_state["_design_approved"] = False
        st.session_state["_design_revisions"] = 0

    d = st.session_state.design_brief
    approved = st.session_state.get("_design_approved", False)
    revisions = st.session_state.get("_design_revisions", 0)
    MAX_REVISIONS = 3

    # Description
    st.markdown(f"""
        <div style="background:#1A1D23; border:1px solid #2A2D35; border-radius:12px;
                    padding:1.2rem 1.4rem; font-size:15px; line-height:1.7; color:#FAFAFA;
                    margin-bottom:1rem;">
            📸 &nbsp; {d.description}
        </div>
    """, unsafe_allow_html=True)

    # Simple design fields
    rows = [
        ("🏷️", "Title",          d.title),
        ("🖼️", "Background",     d.background),
        ("✍️", "Title Font",     d.title_font),
        ("📐", "Title Position", d.title_position),
        ("🎨", "Theme",          d.theme),
    ]
    for icon, label, value in rows:
        col_icon, col_label, col_value = st.columns([0.5, 1.5, 5])
        with col_icon:
            st.markdown(f"<p style='font-size:20px; margin:4px 0'>{icon}</p>", unsafe_allow_html=True)
        with col_label:
            st.markdown(f"<p style='color:#888; margin:6px 0; font-size:13px;'>{label}</p>", unsafe_allow_html=True)
        with col_value:
            st.markdown(f"<p style='margin:6px 0;'>{value}</p>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if not approved:
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✓ Looks Good", type="primary", use_container_width=True):
                st.session_state["_design_approved"] = True
                st.rerun()
        with col2:
            if st.button("✏️ Change Something", use_container_width=True,
                         disabled=revisions >= MAX_REVISIONS):
                st.session_state["_show_design_feedback"] = True
                st.rerun()

        if revisions >= MAX_REVISIONS:
            st.warning("Maximum revisions reached. Please approve the current design.")
        elif st.session_state.get("_show_design_feedback", False):
            feedback = st.text_input(
                "What would you like to change?",
                placeholder="e.g. darker background, warmer colors, more centered subject",
                key="design_feedback",
            )
            revise_label = f"Revise Design ({MAX_REVISIONS - revisions} left)"
            if st.button(revise_label, disabled=not feedback):
                with st.spinner("Revising design..."):
                    st.session_state.design_brief = _propose_design(
                        video_description=st.session_state.video_description,
                        title=st.session_state.final_title,
                        summary=st.session_state.summary_report,
                        feedback=feedback,
                        llm_provider=st.session_state.llm_provider,
                    )
                st.session_state["_design_revisions"] = revisions + 1
                st.session_state["_show_design_feedback"] = False
                st.rerun()
    else:
        st.success("Design approved!")

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_back, col_spacer, col_next = st.columns([1, 3, 1])
    with col_back:
        if st.button("← Back", key="design_back", use_container_width=True):
            st.session_state.design_brief = None
            st.session_state["_design_approved"] = False
            st.session_state["_show_design_feedback"] = False
            st.session_state.stage = "title"
            st.rerun()
    with col_next:
        if st.button("Generate →", key="design_next", type="primary",
                     disabled=not approved, use_container_width=True):
            st.session_state.stage = "done"
            st.rerun()

def show_done():
    # ── Generation phase ───────────────────────────────────────────────────
    if st.session_state.output_image_path is None:
        st.markdown("### ⚙️ Generating your thumbnail...")
        st.markdown("<p style='color:#aaa;'>Hang tight — this takes about 30 seconds.</p>", unsafe_allow_html=True)

        with st.spinner("Building prompt and generating image..."):
            sd_prompt = run_prompt_agent(
                video_description=st.session_state.video_description,
                title=st.session_state.final_title,
                design=st.session_state.design_brief,
                rag=st.session_state.rag_result,
                vision=st.session_state.vision_analysis,
                llm_provider=st.session_state.llm_provider,
            )
            st.session_state.sd_prompt = sd_prompt

            try:
                output_path = generate_thumbnail(
                    positive_prompt=sd_prompt.positive,
                    negative_prompt=sd_prompt.negative,
                    model_name=st.session_state.image_model,
                )
                st.session_state.output_image_path = str(output_path)
            except Exception as e:
                st.session_state.output_image_path = f"ERROR:{e}"

        st.rerun()
        return

    # ── Result phase ───────────────────────────────────────────────────────
    output = st.session_state.output_image_path

    if output.startswith("ERROR"):
        error_detail = output[len("ERROR:"):]
        st.error(f"Image generation failed: {error_detail}")
        st.info("Make sure AUTOMATIC1111 is running with the --api flag.")
    else:
        st.markdown("### 🎉 Your thumbnail is ready!")
        st.image(output, width="stretch")
        st.markdown("<br>", unsafe_allow_html=True)
        col_dl, col_spacer, col_home = st.columns([1, 2, 1])
        with col_dl:
            with open(output, "rb") as f:
                st.download_button(
                    "⬇️ Download",
                    data=f,
                    file_name="thumbnail.png",
                    mime="image/png",
                    use_container_width=True,
                )
        with col_home:
            if st.button("🏠 Back to Home", use_container_width=True):
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.rerun()

    with st.expander("SD Prompt"):
        st.code(st.session_state.sd_prompt.positive, language=None)
        st.caption("Negative:")
        st.code(st.session_state.sd_prompt.negative, language=None)

    with st.expander("Full design brief"):
        d = st.session_state.design_brief
        st.write(f"**Title:**          {st.session_state.final_title.title}")
        st.write(f"**Description:**    {d.description}")
        st.write(f"**Background:**     {d.background}")
        st.write(f"**Title font:**     {d.title_font}")
        st.write(f"**Title position:** {d.title_position}")
        st.write(f"**Theme:**          {d.theme}")

    if output.startswith("ERROR"):
        if st.button("🏠 Back to Home", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()


# ── Router ─────────────────────────────────────────────────────────────────

init_state()
show_sidebar()
show_progress()
st.divider()

stage = st.session_state.stage

if stage == "welcome":
    show_welcome()
elif stage == "description":
    show_description()
elif stage == "reference":
    show_reference()
elif stage == "title":
    show_title()
elif stage == "design":
    show_design()
elif stage == "done":
    show_done()
