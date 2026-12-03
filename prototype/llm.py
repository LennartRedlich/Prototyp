"""LLM factory. The model is exchangeable through environment variables.

LLM_PROVIDER  ollama (default) | anthropic (optional, needs ANTHROPIC_API_KEY)
LLM_MODEL     model tag, default see DEFAULT_OLLAMA_MODEL
OLLAMA_BASE_URL, LLM_SEED, LLM_NUM_CTX, LLM_REASONING
"""
import json
import os
import urllib.request

DEFAULT_OLLAMA_MODEL = "qwen3.5:9b-q4_K_M"
TEMPERATURE = 0.0


def settings() -> dict:
    """Read all LLM settings from the environment (with reproducible defaults)."""
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    return {
        "provider": provider,
        "model": os.getenv("LLM_MODEL") or (DEFAULT_OLLAMA_MODEL if provider == "ollama" else ""),
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        "temperature": TEMPERATURE,
        "seed": int(os.getenv("LLM_SEED", "42")),
        "num_ctx": int(os.getenv("LLM_NUM_CTX", "8192")),
        "reasoning": os.getenv("LLM_REASONING", "false").lower() == "true",
    }


def make_llm():
    """Create the chat model used by both agents."""
    s = settings()
    if s["provider"] == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=s["model"], base_url=s["base_url"], temperature=s["temperature"],
                          seed=s["seed"], num_ctx=s["num_ctx"], num_predict=2048,
                          reasoning=s["reasoning"])
    if s["provider"] == "anthropic":
        if not s["model"]:
            raise SystemExit("LLM_PROVIDER=anthropic requires LLM_MODEL to be set.")
        from langchain_anthropic import ChatAnthropic  # imported only when requested
        return ChatAnthropic(model=s["model"], temperature=s["temperature"], max_tokens=2048)
    raise SystemExit(f"Unknown LLM_PROVIDER '{s['provider']}' (use ollama or anthropic).")


def model_digest(s: dict) -> str | None:
    """Ask the Ollama server for the digest of the model (same value as `ollama list`)."""
    if s["provider"] != "ollama":
        return None
    try:
        with urllib.request.urlopen(f"{s['base_url']}/api/tags", timeout=10) as response:
            models = json.load(response).get("models", [])
    except OSError as exc:
        raise SystemExit(f"Ollama is not reachable at {s['base_url']} ({exc}). "
                         "Start Ollama or set OLLAMA_BASE_URL.")
    for model in models:
        if model.get("name") in (s["model"], f"{s['model']}:latest"):
            return model.get("digest")
    raise SystemExit(f"Model '{s['model']}' is not available in Ollama. Run: ollama pull {s['model']}")
