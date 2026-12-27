from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from core.config import get_settings


def extract_text(content: Any) -> str:
    """Normalize an LLM response content value into a plain string.

    Handles plain strings, lists of content blocks (keeping blocks with
    ``type == "text"`` and strings, ignoring ``extras``/``signature`` and
    non-text blocks), and empty lists.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item:
                    parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text", "")
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(content)


def load_llm(api_key: str | None = None, model: str | None = None, temperature: float | None = None):
    """Load the Google Gemini chat model using application settings."""
    settings = get_settings()

    resolved_key = api_key if api_key is not None else settings.google_api_key
    resolved_model = model if model is not None else settings.llm_model
    resolved_temperature = temperature if temperature is not None else settings.llm_temperature

    llm = ChatGoogleGenerativeAI(
        model=resolved_model,
        google_api_key=resolved_key,
        temperature=resolved_temperature,
    )

    return llm
