# LinkedIn Co-Founder Outreach Suite

An open-source Playwright + local TF-IDF outreach assistant for internship seekers. It discovers **active** Co-Founders on LinkedIn, checks location and recent activity **first** (ignoring inactive profiles even if they match well), scores skills locally with zero LLM API cost, generates natural `<300`-char connection notes, follows up on accepted requests, and cleans up stale pending invitations.

> **Disclaimer:** Provided for personal productivity and educational purposes. Automated interaction with LinkedIn may violate LinkedIn's Terms of Service—use responsibly, keep conservative cooldowns/caps, and never commit your `chrome_profile/` or `outreach_log.csv`.

## Features

- **Active-founder discovery (`active_posts_first`):** Prioritizes Co-Founders actively posting recently (`sortBy="date_posted"`) across rotated search queries (`search_state.json`), then tops up from People search.
- **Location & inactive-first filtering:** Enforces configurable country/city filtering (default: India `geoUrn=102713980`) and detects inactive accounts (`"hasn't posted lately"`, `>= 1 month` old) before sending.
- **Local TF-IDF + skill matching (`matcher.py`):** Scores `Headline`, `About`, `Experience`, and `Activity` against your `skills`, `target_domains`, and `my_bio` (default minimum `40%`) with zero external AI API keys.
- **Natural custom notes + InMail fallback:** Generates varied, grammatically clean `<=300`-char connection notes referencing the founder's company/product and shared skills, plus optional Premium InMail fallback (`>= 65%` match, capped at `3` per run).
- **Follow-up DMs (`follow_up.py`), invite cleanup (`cleanup_invites.py`), & stats (`stats.py`):** Message accepted connections with your resume/portfolio links, withdraw unanswered pending invites (`>= 21` days), and inspect stats.

## Setup

1. Install [uv](https://docs.astral.sh/uv/) and clone this repo:
   ```powershell
   git clone https://github.com/sairaman436/linkedin-cofounder-outreach.git
   cd linkedin-cofounder-outreach
   uv sync
   uv run playwright install chromium
   ```
2. Copy `config.example.json` to `config.json` (auto-created on first run if omitted) and customize:
   - `your_name`, `portfolio_url`, `resume_link`
   - `internship_role`, `value_pitch`, `skills`, `target_domains`, `my_bio`
   - `country_filter`, `geo_urn`, `allowed_locations` (clear `allowed_locations` and `geo_urn` for global search)
   - `min_match_score` (default `40`), `min_activity_score` (default `0.75`), `cooldown_seconds` (default `90`)

## Run

Double-click `start.bat` on Windows for an interactive menu, or run scripts directly:

```powershell
uv run python outreach.py --dry-run   # test matching & modal without clicking Send
uv run python outreach.py             # live outreach with 90s timer
uv run python follow_up.py --dry-run  # preview follow-up DMs for accepted invites
uv run python follow_up.py             # send follow-up DMs
uv run python cleanup_invites.py --dry-run
uv run python stats.py
```
