from dotenv import load_dotenv
import os

load_dotenv()

# Just Testing file
# ── 1. Test Ollama (baseline) ──────────────────────────────────────────────

def test_ollama():
    from langchain_ollama import ChatOllama

    model = ChatOllama(
        model=os.getenv("OLLAMA_MODEL"),
        base_url=os.getenv("OLLAMA_BASE_URL"),
    )
    response = model.invoke("Say hello in one sentence.")
    print(f"Ollama response: {response.content}")


# ── 2. Test Gemini ─────────────────────────────────────────────────────────

def test_gemini():
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL"),
        google_api_key=os.getenv("GEMINI_API_KEY"),
    )
    response = model.invoke("Say hello in one sentence.")
    print(f"Gemini response:  {response.content}")


# ── Run ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing Ollama...")
    test_ollama()

    print("\nTesting Gemini...")
    test_gemini()

    print("\nAll connections working!")
