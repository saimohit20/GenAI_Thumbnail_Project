# AI YouTube Thumbnail Generator

A multi-agent AI pipeline that generates YouTube thumbnails from a video description and an optional reference image.

**Pipeline:** Vision Analysis + RAG → Title → Design → Stable Diffusion

---

## How it works

1. You describe your video and optionally upload a reference thumbnail
2. A **Vision Agent** (Gemini) analyzes the reference image for colors, layout, and emotion
3. A **RAG Agent** retrieves relevant Stable Diffusion prompt patterns from a local vector store (Qdrant)
4. A **Title Agent** proposes titles — you pick one or give feedback to regenerate
5. A **Design Agent** creates a design brief — you approve or request changes
6. A **Prompt Agent** translates the design into a Stable Diffusion prompt
7. **AUTOMATIC1111** generates the final thumbnail image

---


## Prerequisites

Install these before setting up the project:

- [Python 3.10+](https://www.python.org/downloads/)
- [Ollama](https://ollama.com/) — runs the local LLM and embedding model
- [AUTOMATIC1111 Stable Diffusion Web UI](https://github.com/AUTOMATIC1111/stable-diffusion-webui) — generates the image
- A free [Gemini API key](https://aistudio.google.com/app/apikey) — used for vision analysis and text generation

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/saimohit20/GenAI_Thumbnail_Project.git
cd GenAI_Thumbnail_Project
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Create your `.env` file

Create a file named `.env` in the project root with the following content:

```env
# Get a free key at: https://aistudio.google.com/app/apikey
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash

# Ollama settings (defaults work if Ollama is running locally)
OLLAMA_MODEL=qwen3:4b
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_MODEL=nomic-embed-text

# Stable Diffusion (AUTOMATIC1111)
SD_API_URL=http://localhost:7860
```

### 4. Pull Ollama models

```bash
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

### 5. Start AUTOMATIC1111 with the API flag

```bash
cd ~/stable-diffusion-webui   # or wherever you installed it
./webui.sh --api              # Mac/Linux
# webui-user.bat --api        # Windows
```

Wait until you see `Running on local URL: http://127.0.0.1:7860` — then leave that terminal open.

---

## Running the app

Open a new terminal in the project folder and run:

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## Alternative: CLI mode

If you prefer the terminal without a UI:

```bash
python orchestrator.py
```

It will prompt you for the style, video description, and an optional reference image path.

---

## Project structure

```
├── app.py                  # Streamlit UI
├── orchestrator.py         # CLI pipeline (LangGraph)
├── agents/
│   ├── vision_agent.py     # Analyzes reference thumbnail (Gemini Vision)
│   ├── rag_agent.py        # Retrieves SD prompt patterns (Qdrant)
│   ├── title_agent.py      # Proposes and refines titles
│   ├── design_agent.py     # Creates design brief
│   └── prompt_agent.py     # Builds Stable Diffusion prompt
├── knowledge_base/
│   ├── patterns.txt        # SD prompt patterns used for RAG
│   └── rag_store.py        # Qdrant vector store (auto-built on first run)
├── models/
│   └── schemas.py          # Pydantic data models
├── sd/
│   └── generator.py        # Calls AUTOMATIC1111 API
├── utils/
│   ├── llm.py              # LLM factory (Gemini + Ollama fallback)
│   └── styles.py           # Thumbnail style helpers
├── outputs/                # Generated thumbnails saved here
└── requirements.txt
```

---

## Notes

- The RAG vector store (`qdrant_data/`) is built automatically on the first run — this takes ~30 seconds.
- If Gemini API key is not set, the app falls back to Ollama for all text generation (vision analysis will not work without Gemini).
- If AUTOMATIC1111 is not running, the app still completes all steps and shows you the generated SD prompt — only the final image won't be produced.
