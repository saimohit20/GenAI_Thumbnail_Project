import sys
import os
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

load_dotenv()



def get_llm(structured_output=None, temperature: float = 0.7):
    """
    Returns Gemini as the primary LLM.
    Falls back to Ollama if GEMINI_API_KEY is not set.

    temperature: 0.0 = deterministic, 1.0 = creative/varied (default 0.7)
    structured_output: pass a Pydantic class to get validated responses.
    """
    api_key = os.getenv("GEMINI_API_KEY")

    if api_key and api_key != "your_gemini_api_key_here":
        llm = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL"),
            google_api_key=api_key,
            temperature=temperature,
        )
        print("[LLM] Using Gemini")
    else:
        llm = ChatOllama(
            model=os.getenv("OLLAMA_MODEL"),
            base_url=os.getenv("OLLAMA_BASE_URL"),
            temperature=temperature,
        )
        print("[LLM] Using Ollama (fallback)")

    if structured_output:
        return llm.with_structured_output(structured_output)

    return llm