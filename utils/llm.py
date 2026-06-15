import sys
import os
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

load_dotenv()



def get_llm(structured_output=None, temperature: float = 0.7, provider: str = "ollama"):
    """
    Returns the LLM for the given provider.

    provider: "ollama" (default, uses Qwen) or "gemini"
    temperature: 0.0 = deterministic, 1.0 = creative/varied (default 0.7)
    structured_output: pass a Pydantic class to get validated responses.
    """
    if provider == "gemini":
        llm = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL"),
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=temperature,
        )
        print("[LLM] Using Gemini")
    else:
        llm = ChatOllama(
            model=os.getenv("OLLAMA_MODEL"),
            base_url=os.getenv("OLLAMA_BASE_URL"),
            temperature=temperature,
        )
        print("[LLM] Using Ollama (Qwen)")

    if structured_output:
        return llm.with_structured_output(structured_output)

    return llm