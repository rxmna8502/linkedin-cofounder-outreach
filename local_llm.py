"""Optional local LLM client for Ollama and LM Studio with proxy-free localhost calls."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any

# Bypass system HTTP proxies for local Ollama / LM Studio endpoints.
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

BANNED_PHRASES = (
    "energetic intern",
    "ships fast",
    "game-changer",
    "game changer",
    "deep dive",
    "leverage",
    "delve",
    "tapestry",
    "testament",
    "caught my eye",
    "stood out to me",
    "wanted to reach out directly",
    "compounds fast",
    "super motivating",
    "polished wins",
    "from the trenches",
    "keep building",
    "keep pushing",
    "keep shipping",
    "beats overthinking",
    "great post",
    "thanks for sharing",
    "spot-on",
    "always good to see",
    "love seeing",
)


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 4.0) -> dict[str, Any] | None:
    """Perform a GET or POST JSON request against a local LLM server."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with _LOCAL_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except Exception:
        return None


def detect_local_llm(config: dict) -> tuple[str, str, str] | None:
    """Return (provider, base_url, model_name) for Ollama or LM Studio if running, else None."""
    pref = (config.get("llm_provider") or "auto").strip().lower()
    if pref in ("none", "off", "false", "template"):
        return None

    ollama_url = (config.get("ollama_url") or "http://127.0.0.1:11434").rstrip("/")
    lmstudio_url = (config.get("lmstudio_url") or "http://127.0.0.1:1234/v1").rstrip("/")

    if pref in ("auto", "ollama"):
        tags = _http_json(f"{ollama_url}/api/tags", timeout=2.0)
        if tags and isinstance(tags.get("models"), list) and tags["models"]:
            model = (config.get("ollama_model") or "").strip() or tags["models"][0].get("name", "")
            if model:
                return "ollama", ollama_url, model

    if pref in ("auto", "lmstudio"):
        models = _http_json(f"{lmstudio_url}/models", timeout=2.0)
        if models and isinstance(models.get("data"), list) and models["data"]:
            model = (config.get("lmstudio_model") or "").strip() or models["data"][0].get("id", "")
            if model:
                return "lmstudio", lmstudio_url, model

    return None


def _sanitize_output(text: str, max_chars: int | None = None) -> str | None:
    """Clean LLM output and reject placeholders, em dashes, or oversized responses."""
    if not text:
        return None
    cleaned = text.strip()
    # Strip markdown fences or surrounding quotes if a local model added them.
    cleaned = re.sub(r"^```[a-zA-Z]*\n?|```$", "", cleaned).strip()
    if len(cleaned) >= 2 and cleaned[0] in ('"', "'") and cleaned[-1] == cleaned[0]:
        cleaned = cleaned[1:-1].strip()

    # Remove em dashes and double dashes cleanly.
    cleaned = cleaned.replace("\u2014", ", ").replace("\u2013", "-").replace("--", ", ")
    cleaned = re.sub(r"\s+,", ",", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()

    # Reject unfilled template brackets or empty text.
    if not cleaned or any(tok in cleaned for tok in ("[", "]", "{", "}", "<", ">")):
        return None

    lower = cleaned.lower()
    if any(bad in lower for bad in BANNED_PHRASES):
        return None

    if max_chars is not None and len(cleaned) > max_chars:
        return None
    return cleaned


def generate_text_with_local_llm(
    config: dict,
    system_prompt: str,
    user_prompt: str,
    *,
    max_chars: int | None = None,
    backend_info: tuple[str, str, str] | None = None,
) -> str | None:
    """Generate text via Ollama or LM Studio, returning None on failure or invalid output."""
    info = backend_info if backend_info is not None else detect_local_llm(config)
    if not info:
        return None

    provider, base_url, model = info
    timeout = float(config.get("llm_timeout_seconds", 25))

    raw_text = ""
    if provider == "ollama":
        resp = _http_json(
            f"{base_url}/api/chat",
            payload={
                "model": model,
                "stream": False,
                "options": {"temperature": 0.6},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=timeout,
        )
        if resp:
            raw_text = ((resp.get("message") or {}).get("content") or "").strip()
    elif provider == "lmstudio":
        resp = _http_json(
            f"{base_url}/chat/completions",
            payload={
                "model": model,
                "temperature": 0.6,
                "max_tokens": 260,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=timeout,
        )
        if resp and isinstance(resp.get("choices"), list) and resp["choices"]:
            raw_text = ((resp["choices"][0].get("message") or {}).get("content") or "").strip()

    return _sanitize_output(raw_text, max_chars=max_chars)
