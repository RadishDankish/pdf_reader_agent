import os

from openai import OpenAI

from .config import MODEL_NAME, OPENROUTER_API_KEY, OPENROUTER_BASE_URL

FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv(
        "OPENROUTER_FALLBACK_MODELS",
        "openai/gpt-oss-20b:free,nvidia/nemotron-3-super-120b-a12b:free,z-ai/glm-5.2:free",
    ).split(",")
    if m.strip()
]

_RETRYABLE = ("rate limited", "rate_limit", "429", "404", "unavailable")


def check_key() -> bool:
    return bool(OPENROUTER_API_KEY) and "PASTE_YOUR_KEY_HERE" not in OPENROUTER_API_KEY


def stream_chat(messages: list[dict]):
    """Yield response tokens from OpenRouter, falling back to other free models on errors."""
    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=OPENROUTER_API_KEY,
        default_headers={"X-Title": "pdf-reader-agent"},
        max_retries=0,
    )
    last_error: Exception | None = None
    for model in [MODEL_NAME] + FALLBACK_MODELS:
        emitted = False
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
                stream=True,
            )
            for event in stream:
                if event.choices:
                    delta = event.choices[0].delta
                    if delta and delta.content:
                        emitted = True
                        yield delta.content
            return
        except Exception as exc:  # noqa: BLE001 - try next model on any provider error
            message = str(exc).lower()
            last_error = exc
            if not emitted and any(marker in message for marker in _RETRYABLE):
                continue
            raise
    if last_error is not None:
        raise last_error
