"""Local LLM backend — OpenAI or Gemini, selected by LLM_PROVIDER."""
from ..config import (
    GEMINI_MODEL,
    LLM_PROVIDER,
    OPENAI_MODEL,
    GITHUB_MODEL,
    COHERE_MODEL,
    require_gemini_key,
    require_openai_key,
    require_github_key,
    require_cohere_key,
)


def call_openai_llm(prompt: str) -> str:
    """OpenAI Chat Completions backend used by --mode local."""
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "openai is required for --mode local. Install it with:\n"
            "    pip install -r requirements-local.txt"
        ) from e

    client = OpenAI(api_key=require_openai_key())
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return response.choices[0].message.content or ""


def call_gemini_llm(prompt: str) -> str:
    """Gemini backend used by --mode local when LLM_PROVIDER=gemini."""
    try:
        from google import genai  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "google-genai is required for LLM_PROVIDER=gemini. Install it with:\n"
            "    pip install -r requirements-local.txt"
        ) from e

    client = genai.Client(api_key=require_gemini_key())
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config={
            "temperature": 0.2,
            "response_mime_type": "application/json",
            "max_output_tokens": 8192,
        },
    )
    return response.text or ""


def call_github_llm(prompt: str) -> str:
    """GitHub Models backend used by --mode local when LLM_PROVIDER=github."""
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "openai is required for LLM_PROVIDER=github. Install it with:\n"
            "    pip install -r requirements-local.txt"
        ) from e

    client = OpenAI(
        base_url="https://models.inference.ai.azure.com",
        api_key=require_github_key(),
    )
    response = client.chat.completions.create(
        model=GITHUB_MODEL,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content or ""


def call_cohere_llm(prompt: str) -> str:
    """Cohere backend used by --mode local when LLM_PROVIDER=cohere."""
    try:
        import cohere  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "cohere is required for LLM_PROVIDER=cohere. Install it with:\n"
            "    pip install cohere"
        ) from e

    client = cohere.ClientV2(require_cohere_key())
    response = client.chat(
        model=COHERE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        response_format={"type": "json_object"},
    )
    return response.message.content[0].text if response.message.content else ""


def call_local_llm(prompt: str) -> str:
    """Dispatch to the configured local LLM provider."""
    provider = (LLM_PROVIDER or "openai").strip().lower()
    if provider == "openai":
        return call_openai_llm(prompt)
    if provider == "gemini":
        return call_gemini_llm(prompt)
    if provider == "github":
        return call_github_llm(prompt)
    if provider == "cohere":
        return call_cohere_llm(prompt)
    raise RuntimeError(
        f"Unknown LLM_PROVIDER={provider!r}. Use 'openai', 'gemini', 'github', or 'cohere'."
    )
