import sys
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.append(str(Path(__file__).parent))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from models.schemas import ThumbnailStyle
from models import VisionAnalysis, RAGResult, SummaryReport, FinalTitle, DesignBrief
from agents.vision_agent import analyze_image
from agents.rag_agent import run_rag_agent
from agents.title_agent import _propose_titles
from agents.design_agent import _propose_design
from agents.prompt_agent import run_prompt_agent
from sd.generator import generate_thumbnail


# ── Session State ──────────────────────────────────────────────────────────

def init_state():
    defaults = {
        "stage": "input",
        "video_description": "",
        "style": None,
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
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ── Stage 1: Input ─────────────────────────────────────────────────────────

def show_input_stage():
    st.header("Describe your video")

    description = st.text_area(
        "Video description",
        placeholder="e.g. One day trip to Eibsee lake in Germany",
        height=100,
    )

    style = st.selectbox(
        "Thumbnail style",
        options=[s.value for s in ThumbnailStyle],
    )

    uploaded_file = st.file_uploader(
        "Reference thumbnail (optional)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file:
        st.image(uploaded_file, caption="Your reference thumbnail", width=300)

    if st.button("Analyze & Start", type="primary", disabled=not description):
        image_path = None
        if uploaded_file:
            suffix = Path(uploaded_file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                image_path = tmp.name

        st.session_state.video_description = description
        st.session_state.style = ThumbnailStyle(style)
        st.session_state.reference_image_path = image_path

        with st.spinner("Analyzing reference image and retrieving style patterns..."):
            def run_vision():
                if image_path:
                    return analyze_image(image_path)
                return VisionAnalysis(
                    colors="not provided",
                    layout="not provided",
                    text_style="not provided",
                    emotion="not provided",
                    objects=[],
                    overall_description="No reference image was provided.",
                )

            def run_rag():
                return run_rag_agent(description)

            with ThreadPoolExecutor(max_workers=2) as executor:
                vision_result = executor.submit(run_vision).result()
                rag_result = executor.submit(run_rag).result()

        st.session_state.vision_analysis = vision_result
        st.session_state.rag_result = rag_result
        st.session_state.summary_report = SummaryReport(
            vision=vision_result,
            rag=rag_result,
            summary_text="",
        )
        st.session_state.stage = "title"
        st.rerun()


# ── Stage 2: Title ─────────────────────────────────────────────────────────

def show_title_stage():
    st.header("Pick a title")

    v = st.session_state.vision_analysis
    with st.expander("Reference thumbnail analysis", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Colors:** {v.colors}")
            st.write(f"**Layout:** {v.layout}")
            st.write(f"**Emotion:** {v.emotion}")
        with col2:
            st.write(f"**Objects:** {', '.join(v.objects) if v.objects else 'none'}")
            st.write(f"**Description:** {v.overall_description}")

    # Generate proposals on first entry
    if st.session_state.title_proposal is None:
        with st.spinner("Generating title options..."):
            st.session_state.title_proposal = _propose_titles(
                video_description=st.session_state.video_description,
                style=st.session_state.style,
                summary=st.session_state.summary_report,
                previous_titles=[],
                feedback="",
            )

    st.subheader("Title options")
    selected = st.radio("Choose a title:", st.session_state.title_proposal.titles)

    st.divider()
    feedback = st.text_input(
        "Not happy? Give feedback to regenerate:",
        placeholder="e.g. make it shorter, more dramatic, travel-themed",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Use this title", type="primary"):
            st.session_state.final_title = FinalTitle(title=selected)
            st.session_state.stage = "design"
            st.rerun()
    with col2:
        if st.button("Regenerate titles"):
            if not feedback:
                st.warning("Please enter feedback before regenerating.")
            else:
                with st.spinner("Generating new titles..."):
                    previous = st.session_state.all_previous_titles + st.session_state.title_proposal.titles
                    st.session_state.all_previous_titles = previous
                    st.session_state.title_proposal = _propose_titles(
                        video_description=st.session_state.video_description,
                        style=st.session_state.style,
                        summary=st.session_state.summary_report,
                        previous_titles=previous,
                        feedback=feedback,
                    )
                st.rerun()


# ── Stage 3: Design ────────────────────────────────────────────────────────

def show_design_stage():
    st.header("Approve the design")
    st.success(f"Title locked in: **{st.session_state.final_title.title}**")

    # Generate design on first entry
    if st.session_state.design_brief is None:
        with st.spinner("Generating design brief..."):
            st.session_state.design_brief = _propose_design(
                video_description=st.session_state.video_description,
                style=st.session_state.style,
                title=st.session_state.final_title,
                summary=st.session_state.summary_report,
                feedback="",
            )

    d = st.session_state.design_brief

    st.subheader("Proposed design")
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Background:** {d.background}")
        st.write(f"**Color palette:** {d.color_palette}")
        st.write(f"**Layout:** {d.layout}")
    with col2:
        st.write(f"**Font style:** {d.font_style}")
        st.write(f"**Emotion:** {d.emotion}")
        st.write(f"**Subject:** {d.subject}")

    st.divider()
    feedback = st.text_input(
        "Request changes:",
        placeholder="e.g. darker background, warmer colors, more centered",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Approve & Generate Thumbnail", type="primary"):
            st.session_state.stage = "generating"
            st.rerun()
    with col2:
        if st.button("Revise design"):
            if not feedback:
                st.warning("Please enter feedback before revising.")
            else:
                with st.spinner("Revising design..."):
                    st.session_state.design_brief = _propose_design(
                        video_description=st.session_state.video_description,
                        style=st.session_state.style,
                        title=st.session_state.final_title,
                        summary=st.session_state.summary_report,
                        feedback=feedback,
                    )
                st.rerun()


# ── Stage 4: Generating ────────────────────────────────────────────────────

def show_generating_stage():
    st.header("Generating your thumbnail...")

    with st.spinner("Building prompt and generating image — this takes ~30 seconds..."):
        sd_prompt = run_prompt_agent(
            title=st.session_state.final_title,
            design=st.session_state.design_brief,
            rag=st.session_state.rag_result,
            style=st.session_state.style,
        )
        st.session_state.sd_prompt = sd_prompt

        try:
            output_path = generate_thumbnail(
                positive_prompt=sd_prompt.positive,
                negative_prompt=sd_prompt.negative,
            )
            st.session_state.output_image_path = str(output_path)
        except Exception as e:
            st.session_state.output_image_path = f"ERROR:{e}"

    st.session_state.stage = "done"
    st.rerun()


# ── Stage 5: Done ──────────────────────────────────────────────────────────

def show_done_stage():
    st.header("Your thumbnail is ready!")

    output = st.session_state.output_image_path

    if output and not output.startswith("ERROR"):
        st.image(output, caption="Generated Thumbnail", use_container_width=True)
        with open(output, "rb") as f:
            st.download_button(
                "Download Thumbnail",
                data=f,
                file_name="thumbnail.png",
                mime="image/png",
            )
    else:
        st.error("Stable Diffusion is not running. Start AUTOMATIC1111 with the --api flag.")
        st.info("Everything else worked — SD prompt was generated successfully.")

    with st.expander("SD Prompt"):
        st.code(st.session_state.sd_prompt.positive, language=None)
        st.caption("Negative:")
        st.code(st.session_state.sd_prompt.negative, language=None)

    with st.expander("Full design brief"):
        d = st.session_state.design_brief
        st.write(f"**Title:** {st.session_state.final_title.title}")
        st.write(f"**Style:** {st.session_state.style.value}")
        st.write(f"**Background:** {d.background}")
        st.write(f"**Color palette:** {d.color_palette}")
        st.write(f"**Layout:** {d.layout}")
        st.write(f"**Font style:** {d.font_style}")
        st.write(f"**Emotion:** {d.emotion}")
        st.write(f"**Subject:** {d.subject}")

    if st.button("Start over"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# ── App Entry Point ────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Thumbnail Generator",
    layout="centered",
)

st.title("AI YouTube Thumbnail Generator")
st.caption("Vision Analysis → RAG → Title → Design → Stable Diffusion")

init_state()

STAGES = ["Input", "Title", "Design", "Generate", "Done"]
STAGE_INDEX = {"input": 0, "title": 1, "design": 2, "generating": 3, "done": 4}
current_index = STAGE_INDEX.get(st.session_state.stage, 0)
st.progress(current_index / (len(STAGES) - 1), text=f"Step {current_index + 1} of {len(STAGES)}: {STAGES[current_index]}")
st.divider()

if st.session_state.stage == "input":
    show_input_stage()
elif st.session_state.stage == "title":
    show_title_stage()
elif st.session_state.stage == "design":
    show_design_stage()
elif st.session_state.stage == "generating":
    show_generating_stage()
elif st.session_state.stage == "done":
    show_done_stage()