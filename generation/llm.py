from langchain_google_genai import ChatGoogleGenerativeAI

from core.config import get_settings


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
