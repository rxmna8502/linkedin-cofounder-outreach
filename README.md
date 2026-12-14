# LinkedIn Co-Founder Outreach Suite

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Playwright](https://img.shields.io/badge/playwright-chromium-green.svg)](https://playwright.dev/python/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An open-source Playwright + local TF-IDF outreach assistant built for internship seekers. It discovers **active** Co-Founders on LinkedIn, checks location and recent activity **first** (ignoring inactive accounts even when their profile matches well), scores skill overlap locally with zero LLM API cost, generates natural `<300`-character connection notes, follows up on accepted requests, and cleans up stale pending invitations.

> **Disclaimer:** Provided for personal productivity and educational purposes. Automated interaction with LinkedIn may violate LinkedIn's Terms of Service—use responsibly, keep conservative cooldowns/caps, and never commit your `chrome_profile/` or `outreach_log.csv`.

## Features

- **Active-founder discovery (`active_posts_first`):** Prioritizes Co-Founders actively posting recently (`sortBy="date_posted"`) across rotated search queries (`search_state.json`), then tops up from People search.
- **Location & inactive-first filtering:** Enforces configurable country/city filtering (default: India `geoUrn=102713980`) and detects inactive accounts (`"hasn't posted lately"`, `>= 1 month` old) before sending.
- **Full-profile screening (rules + LLM):** Scrapes `Headline`, `About`, `Experience`, `Education`, `Skills`, and `Activity` to filter out interns (`Founder Intern`, `Founder's Office Intern`, trainees), current students, and student founders before scoring.
- **Local TF-IDF + skill matching (`matcher.py`):** Scores `Headline`, `About`, `Experience`, `Skills`, and `Activity` against your role, `skills`, and `target_domains` (default minimum `40%`) with zero external AI API keys required.
- **Natural custom notes + Free / Premium modes:** Supports **Free / Connect-only mode** (`account_type: "free"` or `--connect-only`, sending without a note to avoid free note caps, with automatic upsell fallback) as well as **Premium mode** (custom `<=300`-char notes + optional InMail fallback `>= 65%` match).
- **Local LLM (Ollama / LM Studio) or OpenAI-compatible API + automatic fallback:** Automatically checks **Ollama** (`127.0.0.1:11434`), **LM Studio** (`127.0.0.1:1234/v1`), or an optional **API key** (`api_key` / `LLM_API_KEY`) for deeper full-profile screening and custom messaging. If none are running, prints a red startup notice and falls back cleanly to built-in rules and templates.
- **Follow-up DMs (`follow_up.py`), stream commenting (`engage_posts.py`), invite cleanup (`cleanup_invites.py`), & stats (`stats.py`):** Message accepted connections with your resume/portfolio links, comment thoughtfully on posts matching your stream/skills, withdraw unanswered pending invites (`>= 21` days), and inspect stats.

## Example Output

```text
[Candidate 1/45 | Sent: 0/15] Aarav Mehta
Profile : https://www.linkedin.com/in/aarav-mehta
Headline: Co-Founder & CTO @ NovaAI | Building LLM developer tools
Location: Hyderabad, Telangana, India
Activity: active (2d ago) (score=0.95)
ML Match: 74.3% (TF-IDF=0.142 | Skills=[Python, AI, LLM] | Activity=active (2d ago))
Custom Note (248/300 chars): "Hi Aarav, really impressed by how NovaAI is building LLM developer tools. I'm seeking a Software & AI Engineering internship where I can contribute with Python—happy to share my resume and projects if you're open to a quick chat!"
Result  : [sent] Connection request + note sent!
Cooldown timer started (90s before next profile)...
```

## Setup

1. Install [uv](https://docs.astral.sh/uv/) and clone this repo:
   ```powershell
   git clone https://github.com/rxmna8502/linkedin-cofounder-outreach.git
   cd linkedin-cofounder-outreach
   uv sync
   uv run playwright install chromium
   ```
2. Copy `config.example.json` to `config.json` (auto-created on first run if omitted) and customize:
   - `your_name`, `portfolio_url`, `resume_link`
   - `internship_role`, `value_pitch`, `skills`, `target_domains`, `my_bio`
   - `country_filter`, `geo_urn`, `allowed_locations` (clear `allowed_locations` and `geo_urn` for global search)
   - `account_type`: `"free"` (default in `config.example.json`: Connect without note + no InMail) or `"premium"` (Connect with note + InMail fallback)
   - `llm_provider`: `"auto"` (tries **Ollama**, **LM Studio**, then **API** if configured, else falls back to rules + templates), `"ollama"`, `"lmstudio"`, `"api"`, or `"none"`
   - `api_base_url`, `api_key` (or `LLM_API_KEY` / `OPENAI_API_KEY` env var), `api_model` (optional OpenAI-compatible fallback endpoint)
   - `min_match_score` (default `40`), `min_activity_score` (default `0.75`), `cooldown_seconds` (default `90`)

## Run

Double-click `start.bat` on Windows for an interactive menu, or run scripts directly:

```powershell
uv run python outreach.py                 # run using config.json settings
uv run python outreach.py --connect-only  # force Free / Connect-only mode (no note, no InMail)
uv run python outreach.py --dry-run       # test matching & modal without clicking Send
uv run python follow_up.py --dry-run      # preview follow-up DMs for accepted invites
uv run python follow_up.py                # send follow-up DMs
uv run python engage_posts.py --dry-run   # preview stream-matched post comments
uv run python engage_posts.py             # review & post comments on relevant posts
uv run python cleanup_invites.py --dry-run
uv run python stats.py
```

---

⭐ If this helped your internship hunt, consider giving the repo a star on [GitHub](https://github.com/rxmna8502/linkedin-cofounder-outreach) so other students can find it!
