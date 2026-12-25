
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"


def load_llm():
    """
    Initialize and return the Gemini API client.
    """

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key not found")

    return genai.Client(api_key=api_key)


def generate_response(
    prompt: str,
    client: genai.Client,
    model_name: str = MODEL_NAME
) -> str:
    """
    Generate a text response using Gemini.
    """

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty")

    response = client.models.generate_content(
        model=model_name,
        contents=prompt
    )

    return response.text or ""
