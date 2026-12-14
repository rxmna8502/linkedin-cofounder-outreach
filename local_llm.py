"""LLM client for local Ollama / LM Studio or an optional OpenAI-compatible API, with fallback helpers."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

# Bypass system HTTP proxies for local Ollama / LM Studio endpoints; keep default opener for external APIs.
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_EXTERNAL_OPENER = urllib.request.build_opener()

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


def _enable_windows_ansi() -> None:
    """Enable ANSI color escape sequences in Windows cmd/PowerShell consoles."""
    if os.name == "nt":
        try:
            os.system("")
        except Exception:
            pass


def resolve_api_settings(config: dict) -> tuple[str, str, str]:
    """Return (base_url, api_key, model) from config or environment variables."""
    base_url = (config.get("api_base_url") or os.getenv("LLM_API_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/")
    api_key = (config.get("api_key") or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    model = (config.get("api_model") or os.getenv("LLM_API_MODEL") or "gpt-4o-mini").strip()
    return base_url, api_key, model


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 4.0,
    headers: dict[str, str] | None = None,
    use_proxy: bool = False,
) -> dict[str, Any] | None:
    """Perform a GET or POST JSON request against a local or external LLM endpoint."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers: dict[str, str] = {}
    if payload is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST" if data else "GET")
    opener = _EXTERNAL_OPENER if use_proxy else _LOCAL_OPENER
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except Exception:
        return None


def detect_local_llm(config: dict) -> tuple[str, str, str] | None:
    """Return (provider, base_url, model_name) for Ollama, LM Studio, or configured API, else None."""
    pref = (config.get("llm_provider") or "auto").strip().lower()
    if pref in ("none", "off", "false", "template"):
        return None

    ollama_url = (config.get("ollama_url") or "http://127.0.0.1:11434").rstrip("/")
    configured_lms = (config.get("lmstudio_url") or "").strip().rstrip("/")
    lmstudio_candidates: list[str] = []
    for cand in (configured_lms, "http://127.0.0.1:1234/v1", "http://127.0.0.1:8000/v1"):
        if not cand:
            continue
        norm = cand if cand.endswith("/v1") else f"{cand}/v1"
        if norm not in lmstudio_candidates:
            lmstudio_candidates.append(norm)
    api_url, api_key, api_model = resolve_api_settings(config)

    if pref in ("auto", "ollama"):
        tags = _http_json(f"{ollama_url}/api/tags", timeout=2.0, use_proxy=False)
        if tags and isinstance(tags.get("models"), list) and tags["models"]:
            model = (config.get("ollama_model") or "").strip() or tags["models"][0].get("name", "")
            if model:
                return "ollama", ollama_url, model

    if pref in ("auto", "lmstudio"):
        for lms_url in lmstudio_candidates:
            models = _http_json(f"{lms_url}/models", timeout=2.0, use_proxy=False)
            if models and isinstance(models.get("data"), list) and models["data"]:
                chat_ids = [
                    str(m.get("id", ""))
                    for m in models["data"]
                    if m.get("id") and "embed" not in str(m.get("id", "")).lower()
                ]
                model = (config.get("lmstudio_model") or "").strip() or (
                    chat_ids[0] if chat_ids else str(models["data"][0].get("id", ""))
                )
                if model:
                    return "lmstudio", lms_url, model

    if pref in ("auto", "api") and api_key and api_model:
        return "api", api_url, api_model

    return None


def print_llm_status_banner(llm_backend: tuple[str, str, str] | None) -> None:
    """Print active LLM backend, or a bright RED warning banner prompting user to start local LLM or add an API key."""
    _enable_windows_ansi()
    red_bold = "\033[1;91m"
    red = "\033[91m"
    green = "\033[92m"
    reset = "\033[0m"

    if llm_backend:
        provider, _, model = llm_backend
        label = f"API ({model})" if provider == "api" else f"Local LLM: {provider} ({model})"
        print(f"{green}[LLM READY] {label} | Full-profile screening + personalized drafting active.{reset}")
        return

    print(f"\n{red_bold}" + "=" * 74)
    print("[NOTICE] START YOUR LOCAL LLM OR ADD AN API KEY FOR BETTER EXPERIENCE!")
    print(f"{reset}{red}" + "-" * 74)
    print("  No Ollama, LM Studio, or API key detected right now.")
    print("  1) Local (Free): Start LM Studio Server (port 1234/8000) or Ollama (port 11434), OR")
    print("  2) API Fallback: Set 'api_key' / 'api_base_url' in config.json (or LLM_API_KEY env).")
    print("  Continuing in FALLBACK MODE: full-profile rules + TF-IDF scorer + templates.")
    print(f"{red_bold}" + "=" * 74 + f"{reset}\n")


def _chat_completion(
    config: dict,
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float = 0.6,
    max_tokens: int = 260,
    backend_info: tuple[str, str, str] | None = None,
) -> str:
    """Send a chat completion request to Ollama, LM Studio, or an OpenAI-compatible API."""
    info = backend_info if backend_info is not None else detect_local_llm(config)
    if not info:
        return ""

    provider, base_url, model = info
    timeout = float(config.get("llm_timeout_seconds", 45))

    if provider == "ollama":
        resp = _http_json(
            f"{base_url}/api/chat",
            payload={
                "model": model,
                "stream": False,
                "options": {"temperature": temperature},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=timeout,
            use_proxy=False,
        )
        if resp:
            return ((resp.get("message") or {}).get("content") or "").strip()
        return ""

    headers: dict[str, str] | None = None
    use_proxy = False
    if provider == "api":
        _, api_key, _ = resolve_api_settings(config)
        if not api_key:
            return ""
        headers = {"Authorization": f"Bearer {api_key}"}
        use_proxy = True

    base_payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if provider == "lmstudio":
        # Avoid thinking models burning the token budget inside reasoning_content.
        fast_payload = {
            **base_payload,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp = _http_json(
            f"{base_url}/chat/completions",
            payload=fast_payload,
            timeout=timeout,
            headers=headers,
            use_proxy=use_proxy,
        )
        if resp is None:
            resp = _http_json(
                f"{base_url}/chat/completions",
                payload=base_payload,
                timeout=timeout,
                headers=headers,
                use_proxy=use_proxy,
            )
    else:
        resp = _http_json(
            f"{base_url}/chat/completions",
            payload=base_payload,
            timeout=timeout,
            headers=headers,
            use_proxy=use_proxy,
        )
    if resp and isinstance(resp.get("choices"), list) and resp["choices"]:
        return ((resp["choices"][0].get("message") or {}).get("content") or "").strip()
    return ""


def _sanitize_output(text: str, max_chars: int | None = None) -> str | None:
    """Clean LLM output and reject placeholders, em dashes, or oversized responses."""
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\n?|```$", "", cleaned).strip()
    if len(cleaned) >= 2 and cleaned[0] in ('"', "'") and cleaned[-1] == cleaned[0]:
        cleaned = cleaned[1:-1].strip()

    cleaned = cleaned.replace("\u2014", ", ").replace("\u2013", "-").replace("--", ", ")
    cleaned = re.sub(r"\s+,", ",", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()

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
    """Generate clean outreach text via Ollama, LM Studio, or API; return None on failure."""
    raw_text = _chat_completion(
        config,
        system_prompt,
        user_prompt,
        temperature=0.6,
        max_tokens=280,
        backend_info=backend_info,
    )
    return _sanitize_output(raw_text, max_chars=max_chars)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from an LLM response."""
    if not raw_text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\n?|```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


def evaluate_profile_with_local_llm(
    config: dict,
    profile_data: dict[str, str],
    *,
    backend_info: tuple[str, str, str] | None = None,
) -> dict[str, Any] | None:
    """Ask the active LLM to inspect the entire profile and judge decision-maker status."""
    role = config.get("internship_role", "Software & AI Engineering")
    system_prompt = (
        "You screen LinkedIn profiles for a Software & AI Engineering internship seeker. "
        "Your job is to inspect the FULL profile (Headline, About, Experience, Education, Skills, Activity) "
        "and decide if this person is an actual established decision-maker who can hire interns, OR an intern/student/peer.\n"
        "STRICT REJECTION RULES:\n"
        "- Reject ALL interns (Founder Intern, Co-Founder Intern, Founder's Office Intern, Summer Intern, Trainee, Apprentice).\n"
        "- Reject ALL current students, including STUDENT FOUNDERS (e.g., B.Tech/B.E./M.Tech/BBA/undergrad currently pursuing a degree or running a campus/college startup while in college).\n"
        "- Reject job/internship seekers, college club leads, and non-decision-maker junior employees.\n"
        "- Approve ONLY real Founders, Co-Founders, CEOs, CTOs, Engineering Leads, or Hiring Managers of real companies.\n"
        "Respond with ONLY valid JSON matching:\n"
        '{"decision_maker": true/false, "is_student_or_intern": true/false, '
        '"category": "real_founder|hiring_lead|student_founder|intern|student|job_seeker|non_decision_maker", '
        '"reason": "short 1-sentence reason grounded in Experience/Education/Headline"}'
    )
    user_prompt = (
        f"Target internship role: {role}\n\n"
        f"HEADLINE: {profile_data.get('headline', '')[:250]}\n"
        f"LOCATION: {profile_data.get('location', '')[:100]}\n"
        f"ABOUT: {profile_data.get('about', '')[:700]}\n"
        f"CURRENT EXPERIENCE: {profile_data.get('current_experience', '')[:500]}\n"
        f"FULL EXPERIENCE: {profile_data.get('experience', '')[:950]}\n"
        f"EDUCATION: {profile_data.get('education', '')[:700]}\n"
        f"SKILLS: {profile_data.get('skills', '')[:300]}\n"
        f"ACTIVITY: {profile_data.get('activity', '')[:400]}\n"
    )
    raw = _chat_completion(
        config,
        system_prompt,
        user_prompt,
        temperature=0.1,
        max_tokens=220,
        backend_info=backend_info,
    )
    parsed = _extract_json_object(raw)
    if not parsed or "decision_maker" not in parsed:
        return None

    return {
        "decision_maker": bool(parsed.get("decision_maker")),
        "is_student_or_intern": bool(parsed.get("is_student_or_intern")),
        "category": str(parsed.get("category") or "").strip().lower(),
        "reason": str(parsed.get("reason") or "LLM profile check").strip()[:220],
    }
