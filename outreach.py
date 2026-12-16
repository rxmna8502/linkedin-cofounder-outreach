"""LinkedIn Co-Founder internship outreach with active-user discovery, local ML matching, and 90s timer."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus, urlparse

from playwright.sync_api import Error as PlaywrightError, Locator, Page, TimeoutError as PlaywrightTimeoutError, sync_playwright

from local_llm import detect_local_llm, print_llm_status_banner
from matcher import (
    MAX_NOTE_CHARS,
    classify_candidate_profile,
    generate_custom_note,
    generate_inmail,
    score_activity,
    score_profile,
)

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
EXAMPLE_CONFIG_PATH = BASE_DIR / "config.example.json"
LOG_PATH = BASE_DIR / "outreach_log.csv"
STATE_PATH = BASE_DIR / "search_state.json"
PROFILE_DIR = BASE_DIR / "chrome_profile"
PW_TMP_DIR = BASE_DIR / ".pw_tmp"


def ensure_playwright_temp_dir() -> Path:
    """Point Node/Playwright's temp dir to a local writable folder so Windows AppData Temp EPERM won't block launch."""
    PW_TMP_DIR.mkdir(parents=True, exist_ok=True)
    for stale in PW_TMP_DIR.glob("playwright-artifacts-*"):
        shutil.rmtree(stale, ignore_errors=True)
    tmp_str = str(PW_TMP_DIR)
    os.environ["TEMP"] = tmp_str
    os.environ["TMP"] = tmp_str
    os.environ["TMPDIR"] = tmp_str
    return PW_TMP_DIR


def load_config() -> dict:
    """Load user settings from config.json, creating it from config.example.json if missing."""
    if not CONFIG_PATH.exists() and EXAMPLE_CONFIG_PATH.exists():
        CONFIG_PATH.write_text(EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_profile_url(url: str) -> str:
    """Strip tracking query parameters from a LinkedIn profile URL."""
    parsed = urlparse(url)
    clean_path = parsed.path.rstrip("/")
    if not clean_path.startswith("/in/"):
        return ""
    return f"https://www.linkedin.com{clean_path}"


PERMANENT_STATUSES = {
    "sent",
    "sent_no_note",
    "sent_inmail",
    "followed_up",
    "skipped_pending",
    "skipped_location",
    "skipped_low_match",
    "skipped_inactive",
    "skipped_not_founder",
    "skipped_no_connect",
    "skipped_email_required",
}


def load_seen_urls() -> set[str]:
    """Return profile URLs with permanent outcomes so transient errors can be retried."""
    if not LOG_PATH.exists():
        return set()
    with LOG_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return {
            row["profile_url"]
            for row in reader
            if row.get("profile_url") and row.get("status", "") in PERMANENT_STATUSES
        }


def next_search_cursor(config: dict) -> tuple[str, int]:
    """Rotate across configured search queries and advance page numbers between runs."""
    queries = [q.strip() for q in config.get("search_queries", []) if q.strip()]
    if not queries:
        queries = [config.get("search_query", "Co-Founder")]

    state: dict = {"query_index": 0, "pages": {}}
    if STATE_PATH.exists():
        try:
            state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass

    idx = int(state.get("query_index", 0)) % len(queries)
    query = queries[idx]
    pages_map = state.get("pages", {}) if isinstance(state.get("pages"), dict) else {}
    start_page = int(pages_map.get(query, 1))
    if start_page > 15:
        start_page = 1

    # Advance pointer immediately for next run.
    state["query_index"] = (idx + 1) % len(queries)
    pages_map[query] = start_page + 3
    state["pages"] = pages_map
    try:
        STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except Exception:
        pass
    return query, start_page


def append_log(
    status: str,
    name: str,
    headline: str,
    profile_url: str,
    note: str,
    match_score: float = 0.0,
    activity: str = "",
    matched_skills: str = "",
) -> None:
    """Append an outreach outcome row to outreach_log.csv."""
    file_exists = LOG_PATH.exists()
    with LOG_PATH.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp_utc",
                "status",
                "match_score",
                "activity",
                "matched_skills",
                "name",
                "headline",
                "profile_url",
                "note",
            ],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "status": status,
                "match_score": match_score,
                "activity": activity,
                "matched_skills": matched_skills,
                "name": name,
                "headline": headline,
                "profile_url": profile_url,
                "note": note,
            }
        )


def copy_to_clipboard(text: str) -> bool:
    """Copy text to the Windows clipboard using UTF-16LE for clip.exe."""
    try:
        subprocess.run(["clip"], input=text.encode("utf-16-le"), check=True)
        return True
    except Exception:
        return False


def _scroll_by(page: Page, dy: int) -> None:
    """Scroll safely via JS instead of CDP mouseWheel (avoids Windows dispatchMouseEvent errors)."""
    try:
        page.evaluate(f"window.scrollBy(0, {int(dy)})")
    except Exception:
        pass


def goto_safe(page: Page, url: str, wait_selector: str = "main", timeout_ms: int = 60000) -> None:
    """Navigate without hanging on LinkedIn's background asset loads."""
    page.goto(url, wait_until="commit", timeout=timeout_ms)
    try:
        page.wait_for_selector(wait_selector, timeout=20000)
    except PlaywrightTimeoutError:
        pass
    page.wait_for_timeout(1500)


def ensure_logged_in(page: Page) -> bool:
    """Pause if LinkedIn redirected to login or a verification challenge."""
    current = page.url.lower()
    if any(token in current for token in ("/login", "/checkpoint", "/authwall", "uas/login")):
        input(
            "\nLinkedIn needs login or security verification in the browser window. "
            "Complete it there, then press [Enter] to continue... "
        )
        return True
    return False


def extract_profiles_from_people_search(page: Page) -> list[dict[str, str]]:
    """Extract only the primary person per search card, skipping mutual-connection links."""
    js = """
    () => {
      const root = document.querySelector('main') || document.body;
      const results = [];
      const seen = new Set();

      const extractNameFromLink = (a) => {
        const hiddenSpan = a.querySelector("span[aria-hidden='true']");
        let rawText = (hiddenSpan ? hiddenSpan.innerText : a.innerText) || '';
        rawText = rawText.replace(/\\s+/g, ' ').trim();
        if (!rawText) return '';
        const lower = rawText.toLowerCase();
        if (lower === 'linkedin member' || (lower.startsWith('view ') && lower.endsWith(' profile'))) {
          return '';
        }
        let name = rawText.split('•')[0].trim();
        name = name.replace(/\\s+View\\s+.*$/i, '').trim();
        if (!name || name.length > 80) return '';
        return name;
      };

      const isMutualLink = (a, card) => {
        let el = a.parentElement;
        while (el && el !== card) {
          const t = (el.innerText || '').toLowerCase();
          if (t.includes('mutual connection') || t.includes('is a mutual') || t.includes('other mutual')) {
            return true;
          }
          break;
        }
        return false;
      };

      const cleanUrlFor = (a) => {
        const href = a.getAttribute('href') || '';
        try {
          const url = new URL(href, 'https://www.linkedin.com');
          const path = url.pathname.replace(/\\/+$/, '');
          if (!path.startsWith('/in/') || path === '/in/me') return '';
          return 'https://www.linkedin.com' + path;
        } catch {
          return '';
        }
      };

      let cards = Array.from(root.querySelectorAll(
        "div[data-view-name='search-entity-result-universal-template'], li.reusable-search__result-container"
      ));
      if (cards.length === 0) {
        cards = Array.from(root.querySelectorAll("ul[role='list'] > li, div[role='listitem']"));
      }

      if (cards.length > 0) {
        for (const card of cards) {
          const links = Array.from(card.querySelectorAll("a[href*='/in/']"));
          for (const a of links) {
            if (isMutualLink(a, card)) continue;
            const cleanUrl = cleanUrlFor(a);
            if (!cleanUrl || seen.has(cleanUrl)) continue;
            const name = extractNameFromLink(a);
            if (!name) continue;

            const lines = (card.innerText || '')
              .split('\\n')
              .map(s => s.trim())
              .filter(Boolean)
              .filter(s => !s.includes(name) && !/^(1st|2nd|3rd|Connect|Follow|Message|Pending)$/i.test(s));
            const candidate = lines.find(s => s.length >= 6 && !/^\\d+\\+?\\s*(mutual|followers?|connections?)/i.test(s));
            const headline = candidate ? candidate.slice(0, 120) : '';

            seen.add(cleanUrl);
            results.push({ name, headline, profile_url: cleanUrl });
            break;
          }
        }
        if (results.length > 0) return results;
      }

      const links = Array.from(root.querySelectorAll("a[href*='/in/']"));
      for (const a of links) {
        if (isMutualLink(a, root)) continue;
        const cleanUrl = cleanUrlFor(a);
        if (!cleanUrl || seen.has(cleanUrl)) continue;
        const name = extractNameFromLink(a);
        if (!name) continue;
        seen.add(cleanUrl);
        results.push({ name, headline: '', profile_url: cleanUrl });
      }
      return results;
    }
    """
    return page.evaluate(js)


def extract_active_authors_from_posts_search(page: Page) -> list[dict[str, str]]:
    """Extract recently active post authors from LinkedIn Content search."""
    js = """
    () => {
      const root = document.querySelector('main') || document.body;
      const results = [];
      const seen = new Set();

      const posts = Array.from(root.querySelectorAll(
        "div.feed-shared-update-v2, div[data-urn*='activity'], li.artdeco-card, div[role='listitem']"
      ));

      for (const post of posts) {
        const actorLink = post.querySelector("a[href*='/in/']");
        if (!actorLink) continue;
        const href = actorLink.getAttribute('href') || '';
        let cleanUrl = '';
        try {
          const url = new URL(href, 'https://www.linkedin.com');
          const path = url.pathname.replace(/\\/+$/, '');
          if (!path.startsWith('/in/') || path === '/in/me') continue;
          cleanUrl = 'https://www.linkedin.com' + path;
        } catch {
          continue;
        }
        if (seen.has(cleanUrl)) continue;

        const lines = (post.innerText || '').split('\\n').map(s => s.trim()).filter(Boolean);
        // First meaningful non-status line is usually the author's name.
        const nameLine = lines.find(l => l.length >= 2 && l.length <= 60 && !/^(Feed post|Promoted|Follow|Connect)$/i.test(l)) || '';
        const name = nameLine.split('•')[0].trim();
        if (!name || name.toLowerCase() === 'linkedin member') continue;

        const headerLines = lines.slice(0, 4);
        const headlineLine = headerLines.find(l => /founder|co-founder|cofounder|cto|ceo/i.test(l)) || (headerLines[1] || '');
        if (!/founder|co-founder|cofounder/i.test(headerLines.join(' '))) {
          continue;
        }

        seen.add(cleanUrl);
        results.push({
          name,
          headline: headlineLine.slice(0, 120),
          profile_url: cleanUrl,
        });
      }
      return results;
    }
    """
    return page.evaluate(js)


def collect_profiles(page: Page, config: dict, seen_urls: set[str]) -> list[dict[str, str]]:
    """Collect active Co-Founder profiles from rotated search queries and pages."""
    query, start_page = next_search_cursor(config)
    limit = int(config.get("max_profiles_per_run", 15))
    mode = config.get("search_mode", "active_posts_first")
    # Fetch extra candidates because ML/activity filters will skip low-match or dormant profiles.
    candidate_target = min(limit * 3, 45)

    country_filter = (config.get("country_filter") or "").strip()
    geo_urn = (config.get("geo_urn") or "").strip()
    geo_param = f"&geoUrn=%5B%22{quote_plus(geo_urn)}%22%5D" if geo_urn else ""

    print(f"\nUsing search query: '{query}' (Location: {country_filter or 'Global'}, People starting at page {start_page})")
    collected: list[dict[str, str]] = []
    seen_this_run = set(seen_urls)
    encoded = quote_plus(query)

    if mode in ("active_posts_first", "active_posts_only"):
        queries_list = [q.strip() for q in config.get("search_queries", []) if q.strip()] or [query]
        post_queries = [query]
        for q in queries_list:
            if q != query and len(post_queries) < 2:
                post_queries.append(q)

        for pq in post_queries:
            if len(collected) >= candidate_target:
                break
            pq_with_country = f"{pq} {country_filter}".strip() if country_filter and country_filter.lower() not in pq.lower() else pq
            pq_enc = quote_plus(pq_with_country)
            posts_url = (
                f"https://www.linkedin.com/search/results/content/"
                f"?keywords={pq_enc}&sortBy=%22date_posted%22"
            )
            print(f"\nScanning recent posts for active founders ('{pq_with_country}'): {posts_url}")
            goto_safe(page, posts_url, wait_selector="main a[href*='/in/']")
            if ensure_logged_in(page):
                goto_safe(page, posts_url, wait_selector="main a[href*='/in/']")

            for _ in range(8):
                _scroll_by(page, 1800)
                page.wait_for_timeout(900)

            post_authors = extract_active_authors_from_posts_search(page)
            print(f"Found {len(post_authors)} active Co-Founder post authors for '{pq_with_country}'.")
            for item in post_authors:
                if len(collected) >= candidate_target:
                    break
                url = normalize_profile_url(item["profile_url"])
                if not url or url in seen_this_run:
                    continue
                seen_this_run.add(url)
                collected.append(
                    {
                        "name": item["name"],
                        "headline": item["headline"],
                        "profile_url": url,
                        "from_geo_search": False,
                    }
                )

    if mode == "active_posts_only":
        return collected

    page_num = start_page
    max_page = start_page + 7
    while len(collected) < candidate_target and page_num <= max_page:
        search_url = (
            f"https://www.linkedin.com/search/results/people/"
            f"?keywords={encoded}{geo_param}&origin=GLOBAL_SEARCH_HEADER&page={page_num}"
        )
        print(f"\nSearching People page {page_num}: {search_url}")
        goto_safe(page, search_url, wait_selector="main a[href*='/in/']")
        if ensure_logged_in(page):
            goto_safe(page, search_url, wait_selector="main a[href*='/in/']")

        for _ in range(3):
            _scroll_by(page, 1200)
            page.wait_for_timeout(900)

        page_profiles = extract_profiles_from_people_search(page)
        print(f"Found {len(page_profiles)} profile links on page {page_num}.")
        if not page_profiles:
            print(f"Current URL: {page.url}")
            print(f"Page title : {page.title()}")
            break

        for item in page_profiles:
            if len(collected) >= candidate_target:
                break
            url = normalize_profile_url(item["profile_url"])
            if not url or url in seen_this_run:
                continue
            seen_this_run.add(url)
            collected.append(
                {
                    "name": item["name"],
                    "headline": item["headline"],
                    "profile_url": url,
                    "from_geo_search": bool(geo_urn),
                }
            )

        page_num += 1

    return collected


def scrape_profile_details(page: Page, fallback_headline: str = "") -> dict[str, str]:
    """Scroll the full profile page and extract Location, Headline, About, Activity, Experience, Education, and Skills."""
    try:
        page.wait_for_selector("main h1", timeout=8000)
    except PlaywrightTimeoutError:
        pass

    # Scroll far enough down so LinkedIn lazy-loads Activity, Experience, Education, and Skills.
    for _ in range(6):
        _scroll_by(page, 1100)
        page.wait_for_timeout(600)
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(450)

    js = """
    () => {
      const main = document.querySelector('main') || document.body;
      const sections = Array.from(main.querySelectorAll('section'));

      let headline = '';
      let location = '';
      let topCardText = '';
      const h1 = main.querySelector('h1');
      if (h1) {
        // Walk up from h1 to the full profile header card (works on both <section> and <div> layouts).
        let card = h1.parentElement;
        while (card && card !== main) {
          const hasAction = card.querySelector("button, a[href*='custom-invite'], a[aria-label*='Invite'], a[href*='/messaging/']");
          if (hasAction && card.querySelectorAll('h2').length <= 1) {
            const sec = card.closest('section');
            if (sec && main.contains(sec) && sec.querySelector('h1') === h1) card = sec;
            break;
          }
          card = card.parentElement;
        }
        if (!card || card === main) {
          card = h1.closest('section') || h1.parentElement?.parentElement?.parentElement || main;
        }

        topCardText = (card.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 1000);
        const lines = (card.innerText || '').split('\\n').map(s => s.trim()).filter(Boolean);
        const h1Name = (h1.innerText || '').trim();
        const candidate = lines.find(l => l !== h1Name && l.length >= 6 && !/^(1st|2nd|3rd|He\\/Him|She\\/Her|They\\/Them)$/i.test(l));
        if (candidate) headline = candidate.slice(0, 220);

        const locEl = card.querySelector("span.text-body-small.inline.t-black--light.break-words");
        if (locEl && locEl.innerText) {
          location = locEl.innerText.replace(/\\s+/g, ' ').trim();
        } else {
          const locLine = lines.find(l =>
            l !== h1Name &&
            l !== headline &&
            (l.includes(',') || /\\bIndia\\b/i.test(l)) &&
            !/contact info|connections|followers|mutual/i.test(l) &&
            l.length <= 80
          );
          if (locLine) location = locLine;
        }
      }

      if (!topCardText) {
        topCardText = (main.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 900);
      }

      const findSection = (keyword) => {
        for (const sec of sections) {
          const heading = (sec.querySelector('h2, span[aria-hidden="true"]')?.innerText || '').trim().toLowerCase();
          if (heading === keyword || heading.startsWith(keyword)) return sec;
        }
        for (const h2 of main.querySelectorAll('h2, h3')) {
          const ht = (h2.innerText || '').trim().toLowerCase();
          if (ht === keyword || ht.startsWith(keyword)) {
            const box = h2.closest('section, div[data-view-name], div.pvs-header__container')?.parentElement || h2.parentElement?.parentElement;
            if (box) return box;
          }
        }
        return null;
      };

      const sectionText = (keyword, maxLen = 2500) => {
        const sec = findSection(keyword);
        if (!sec) return '';
        return (sec.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, maxLen);
      };

      let about = sectionText('about', 3000);
      let activity = sectionText('activity', 2400);
      const expSec = findSection('experience');
      let experience = expSec ? (expSec.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 4000) : '';
      let currentExperience = '';
      if (expSec) {
        const items = Array.from(expSec.querySelectorAll('li.artdeco-list__item, div[data-view-name="profile-component-entity"]'));
        if (items.length > 0) {
          const activeItems = items.slice(0, 3).map(el => (el.innerText || '').replace(/\\s+/g, ' ').trim());
          const presentOnes = activeItems.filter(txt => /\\bpresent\\b/i.test(txt));
          currentExperience = (presentOnes.length > 0 ? presentOnes.join(' | ') : activeItems[0]).slice(0, 700);
        } else {
          currentExperience = experience.slice(0, 500);
        }
      }
      let education = sectionText('education', 2500);
      let skills = sectionText('skills', 1500);
      let projects = sectionText('projects', 1500);

      if (!about && !activity && !experience && !education) {
        const full = (main.innerText || '').replace(/\\s+/g, ' ').trim();
        about = full.slice(0, 4000);
      }

      return {
        headline,
        location,
        top_card_text: topCardText,
        about,
        activity,
        experience,
        current_experience: currentExperience,
        education,
        skills,
        projects,
      };
    }
    """
    data = page.evaluate(js)
    if not data.get("headline"):
        data["headline"] = fallback_headline
    return data


FOREIGN_LOCATION_MARKERS = (
    "united states",
    "usa",
    "u.s.",
    "united kingdom",
    "uk",
    "london",
    "san francisco",
    "new york",
    "california",
    "texas",
    "seattle",
    "austin",
    "boston",
    "canada",
    "toronto",
    "vancouver",
    "australia",
    "sydney",
    "melbourne",
    "singapore",
    "dubai",
    "united arab emirates",
    "germany",
    "berlin",
    "france",
    "paris",
    "netherlands",
    "pakistan",
    "bangladesh",
)


def is_allowed_location(
    location: str,
    top_card_text: str,
    config: dict,
    headline: str = "",
    from_geo_search: bool = False,
) -> tuple[bool, str]:
    """Ensure the profile matches allowed_locations (India only when configured)."""
    allowed = [loc.strip().lower() for loc in config.get("allowed_locations", []) if loc.strip()]
    if not allowed:
        return True, location or "Global"

    loc_text = (location or "").strip()
    search_blob = f"{loc_text} {top_card_text} {headline}".lower()

    if any(re.search(rf"(?<![a-z]){re.escape(tok)}(?![a-z])", search_blob) for tok in allowed):
        return True, loc_text or "India (matched)"

    for foreign in FOREIGN_LOCATION_MARKERS:
        if re.search(rf"(?<![a-z]){re.escape(foreign)}(?![a-z])", search_blob):
            return False, loc_text or foreign

    if loc_text:
        return False, loc_text

    if from_geo_search:
        return True, "India (via geo-filtered search)"
    return False, "location not listed as India"


def _first_visible(candidates: list[Locator]) -> Locator | None:
    """Return the first locator that exists and is visible."""
    for loc in candidates:
        try:
            count = loc.count()
            for i in range(count):
                item = loc.nth(i)
                if item.is_visible():
                    return item
        except Exception:
            continue
    return None


def _find_top_card_and_connect(page: Page) -> dict:
    """Find and click the profile's Connect action in the DOM, returning diagnostics."""
    js = """
    () => {
      const main = document.querySelector('main') || document.body;
      const h1 = main.querySelector('h1');
      let card = h1 ? h1.parentElement : null;
      while (card && card !== main) {
        const hasAction = card.querySelector("button, a[href*='custom-invite'], a[aria-label*='Invite']");
        if (hasAction && card.querySelectorAll('h2').length <= 1) {
          const sec = card.closest('section');
          if (sec && main.contains(sec) && sec.querySelector('h1') === h1) {
            card = sec;
          }
          break;
        }
        card = card.parentElement;
      }
      if (!card || card === main) {
        card = main.querySelector('section') || main;
      }

      const isVisible = (el) => {
        if (!el) return false;
        const style = window.getComputedStyle(el);
        if (style.display === 'none' || style.visibility === 'hidden') return false;
        const rect = el.getBoundingClientRect();
        return rect.width > 0 && rect.height > 0;
      };

      const describe = (el) => ({
        tag: el.tagName,
        text: (el.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 60),
        aria: el.getAttribute('aria-label') || '',
        href: el.getAttribute('href') || '',
      });

      const controls = Array.from(card.querySelectorAll('button, a')).filter(isVisible);
      const visibleControls = controls.map(describe);

      const pending = controls.find(el => {
        const t = (el.innerText || '').trim().toLowerCase();
        const a = (el.getAttribute('aria-label') || '').toLowerCase();
        return t === 'pending' || a.includes('pending');
      });
      if (pending) {
        return { action: 'pending', visibleControls };
      }

      const direct = controls.find(el => {
        const t = (el.innerText || '').replace(/\\s+/g, ' ').trim().toLowerCase();
        const a = (el.getAttribute('aria-label') || '').toLowerCase();
        const h = (el.getAttribute('href') || '').toLowerCase();
        return (
          t === 'connect' ||
          (a.includes('invite') && a.includes('connect')) ||
          h.includes('custom-invite')
        );
      });

      if (direct) {
        direct.scrollIntoView({ block: 'center' });
        direct.click();
        return { action: 'clicked_direct', target: describe(direct), visibleControls };
      }

      const more = controls.find(el => {
        if (el.tagName !== 'BUTTON') return false;
        const t = (el.innerText || '').replace(/\\s+/g, ' ').trim().toLowerCase();
        const a = (el.getAttribute('aria-label') || '').trim().toLowerCase();
        return t === 'more' || a === 'more' || a === 'more actions' || a.startsWith('more actions');
      });

      if (more) {
        more.scrollIntoView({ block: 'center' });
        more.click();
        return { action: 'clicked_more', target: describe(more), visibleControls };
      }

      return { action: 'not_found', visibleControls };
    }
    """
    return page.evaluate(js)


def _click_connect_in_open_menu(page: Page) -> dict:
    """Find and click Connect inside an open More dropdown."""
    js = """
    () => {
      const isVisible = (el) => {
        const style = window.getComputedStyle(el);
        if (style.display === 'none' || style.visibility === 'hidden') return false;
        const rect = el.getBoundingClientRect();
        return rect.width > 0 && rect.height > 0;
      };
      const menus = Array.from(document.querySelectorAll(
        "div[role='menu'], div.artdeco-dropdown__content--is-open, [role='listbox'], div.artdeco-dropdown__content[aria-hidden='false'], [role='dialog'], [popover]:popover-open"
      )).filter(isVisible);

      const candidates = [];
      for (const menu of menus) {
        candidates.push(...menu.querySelectorAll("button, a, div[role='button'], [role='menuitem'], [role='option'], li"));
      }
      if (candidates.length === 0) {
        candidates.push(...document.querySelectorAll("[role='menuitem'], a[href*='custom-invite']"));
      }

      const items = [];
      for (const el of candidates) {
        if (!isVisible(el)) continue;
        const t = (el.innerText || '').replace(/\\s+/g, ' ').trim();
        const a = (el.getAttribute('aria-label') || '');
        const h = (el.getAttribute('href') || '');
        items.push({ tag: el.tagName, text: t.slice(0, 60), aria: a, href: h });
        if (
          t.toLowerCase() === 'connect' ||
          (a.toLowerCase().includes('invite') && a.toLowerCase().includes('connect')) ||
          h.toLowerCase().includes('custom-invite')
        ) {
          el.click();
          return { clicked: true, target: { tag: el.tagName, text: t, aria: a, href: h }, items };
        }
      }
      return { clicked: false, items };
    }
    """
    return page.evaluate(js)


def _find_invite_dialog(page: Page) -> Locator | None:
    """Locate LinkedIn's actual invite modal (ignoring chat/other dialogs)."""
    selectors = [
        "div[role='dialog']",
        "div.artdeco-modal",
        "[aria-modal='true']",
        "dialog[open]",
    ]
    invite_markers = (
        "add a note",
        "send without a note",
        "invitation",
        "send now",
        "verify this member",
        "weekly invitation",
    )
    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline:
        if "/custom-invite" in page.url:
            return page.locator("main").first
        for sel in selectors:
            loc = page.locator(sel)
            try:
                for i in range(loc.count()):
                    item = loc.nth(i)
                    if not item.is_visible():
                        continue
                    txt = (item.inner_text() or "").lower()
                    if any(m in txt for m in invite_markers) or item.locator("textarea").count() > 0:
                        return item
            except Exception:
                continue
        page.wait_for_timeout(250)
    return None


def send_connection_request(
    page: Page,
    note: str,
    dry_run: bool = False,
    send_note: bool = True,
) -> tuple[str, str]:
    """Click Connect, optionally add a note (or send without a note for free accounts), and Send."""
    info = _find_top_card_and_connect(page)
    action = info.get("action")

    if action == "pending":
        return "skipped_pending", "Already pending."
    if action == "not_found":
        return "skipped_no_connect", f"Connect/More not found in top card. Controls: {info.get('visibleControls')}"

    clicked_target = info.get("target")
    if action == "clicked_more":
        page.wait_for_timeout(900)
        menu_res = _click_connect_in_open_menu(page)
        if not menu_res.get("clicked"):
            return (
                "skipped_no_connect",
                f"No Connect inside More menu (Follow-only or already connected). Menu items: {menu_res.get('items')}",
            )
        clicked_target = menu_res.get("target")

    page.wait_for_timeout(800)

    dialog = _find_invite_dialog(page)
    if dialog is None:
        post_check = page.evaluate("""
        () => Array.from(document.querySelectorAll('main button')).some(
          b => (b.innerText || '').trim().toLowerCase() === 'pending'
        )
        """)
        if post_check:
            return "sent_no_note", "Connected immediately (LinkedIn did not open a note modal)."
        return (
            "failed_no_dialog",
            f"Clicked {clicked_target}, URL={page.url}, but no invite modal appeared. Top controls: {info.get('visibleControls')}",
        )

    dialog_text = (dialog.inner_text() or "").lower()
    if "weekly invitation limit" in dialog_text or "reached the weekly" in dialog_text:
        return "limit_reached", "Stopped: LinkedIn weekly invitation limit reached."
    if "security verification" in dialog_text or "captcha" in dialog_text:
        return "challenge", "Stopped: LinkedIn requested security verification."

    if dialog.locator("input[name='email'], input[type='email']").count() > 0 or "verify this member knows you" in dialog_text:
        dismiss = _first_visible([dialog.locator("button[aria-label='Dismiss'], button:has-text('Cancel')")])
        if dismiss:
            dismiss.click(timeout=3000)
        return "skipped_email_required", "Skipped: LinkedIn asked for recipient's email."

    def _send_without_note() -> tuple[str, str]:
        if dry_run:
            dismiss = _first_visible([dialog.locator("button[aria-label='Dismiss'], button:has-text('Cancel')")])
            if dismiss:
                dismiss.click(timeout=3000)
            return "dry_run", "Dry run: Connect-only verified without clicking Send."
        no_note_btn = _first_visible([
            dialog.locator("button[aria-label='Send without a note']"),
            dialog.locator("button:has-text('Send without a note')"),
            dialog.locator("button[aria-label='Send invitation']"),
            dialog.locator("button[aria-label='Send now']"),
            dialog.locator("button:has-text('Send')"),
        ])
        if not no_note_btn or no_note_btn.is_disabled():
            return "failed_no_send", "Connect-only: Send without a note button was not available."
        no_note_btn.click(timeout=5000)
        page.wait_for_timeout(1500)
        return "sent_no_note", "Connection request sent without note (connect-only mode)!"

    if not send_note:
        return _send_without_note()

    # If LinkedIn shows a free-tier custom-note paywall/limit, fall back to Send without a note.
    if ("free" in dialog_text and "note" in dialog_text and "upgrade" in dialog_text) or (
        "personalized invitation" in dialog_text and "limit" in dialog_text
    ):
        return _send_without_note()

    add_note_btn = _first_visible([
        dialog.locator("button[aria-label='Add a note']"),
        dialog.locator("button:has-text('Add a note')"),
        dialog.locator("a:has-text('Add a note')"),
    ])
    if add_note_btn:
        if add_note_btn.is_disabled():
            return _send_without_note()
        add_note_btn.click(timeout=5000)
        page.wait_for_timeout(400)
        post_click_txt = (dialog.inner_text() or "").lower()
        if "upgrade" in post_click_txt or "try premium" in post_click_txt:
            return _send_without_note()

    note_box = None
    textarea_deadline = time.monotonic() + 3.0
    while time.monotonic() < textarea_deadline:
        note_box = _first_visible([
            dialog.locator("textarea[name='message']"),
            dialog.locator("textarea#custom-message"),
            dialog.locator("textarea"),
            dialog.locator("[contenteditable='true']"),
            dialog.locator("[role='textbox']"),
            dialog.locator("input[type='text']"),
            page.locator("textarea[name='message'], textarea#custom-message"),
            page.locator("div[role='dialog'] textarea, div.artdeco-modal textarea, [aria-modal='true'] textarea"),
            page.locator("div[role='dialog'] [contenteditable='true'], div.artdeco-modal [contenteditable='true']"),
            page.locator("div[role='dialog'] [role='textbox'], div.artdeco-modal [role='textbox']"),
            page.locator("textarea"),
        ])
        if note_box:
            break
        try:
            if dialog.locator("iframe").count() > 0:
                frame = dialog.frame_locator("iframe").first
                f_box = _first_visible([
                    frame.locator("textarea[name='message']"),
                    frame.locator("textarea"),
                    frame.locator("[contenteditable='true']"),
                    frame.locator("[role='textbox']"),
                ])
                if f_box:
                    note_box = f_box
                    break
        except Exception:
            pass
        page.wait_for_timeout(250)

    if not note_box:
        for fallback_sel in ("textarea", "[contenteditable='true']", "[role='textbox']"):
            loc = dialog.locator(fallback_sel)
            if loc.count() > 0:
                note_box = loc.first
                break

    if not note_box:
        btns = []
        tags_info = []
        try:
            btns = [b.strip() for b in dialog.locator("button, a").all_inner_texts() if b.strip()][:10]
            tags_info = dialog.evaluate("""el => Array.from(el.querySelectorAll('textarea, input, [contenteditable], [role], iframe')).slice(0, 15).map(n => ({tag: n.tagName, role: n.getAttribute('role'), ce: n.getAttribute('contenteditable'), name: n.getAttribute('name'), id: n.id, vis: n.offsetWidth + 'x' + n.offsetHeight}))""")
        except Exception:
            pass
        snippet = " ".join((dialog.inner_text() or "").split())[:180]
        return "failed_no_textarea", f"No input found. Dialog text='{snippet}' | Buttons={btns} | Inputs={tags_info}"

    note_box.click(timeout=3000)
    try:
        note_box.fill(note)
    except Exception:
        page.keyboard.type(note, delay=10)
    page.wait_for_timeout(500)

    if dry_run:
        dismiss = _first_visible([dialog.locator("button[aria-label='Dismiss'], button:has-text('Cancel')")])
        if dismiss:
            dismiss.click(timeout=3000)
        return "dry_run", "Dry run: Connect + note verified without clicking Send."

    send_btn = _first_visible([
        dialog.locator("button[aria-label='Send invitation']"),
        dialog.locator("button[aria-label='Send now']"),
        dialog.locator("button[aria-label='Send']"),
        dialog.locator("button:has-text('Send')"),
    ])
    if not send_btn:
        return "failed_no_send", "Note filled, but Send button was not found."

    if send_btn.is_disabled():
        note_box.click(timeout=3000)
        page.keyboard.press("Control+A")
        page.keyboard.press("Backspace")
        page.keyboard.type(note, delay=10)
        page.wait_for_timeout(400)

    if send_btn.is_disabled():
        return "failed_send_disabled", "Note filled, but Send button remained disabled."

    send_btn.click(timeout=5000)
    page.wait_for_timeout(1500)
    return "sent", "Connection request + note sent!"


def send_inmail_request(page: Page, subject: str, body: str, dry_run: bool = False) -> tuple[str, str]:
    """Fallback for high-match Follow-only founders using LinkedIn Premium InMail."""
    # Walk from h1 to the real profile top card (handles both <section> and <div> layouts).
    click_info = page.evaluate("""
    () => {
      const main = document.querySelector('main') || document.body;
      const h1 = main.querySelector('h1');
      let card = h1 ? h1.parentElement : null;
      while (card && card !== main) {
        const hasAction = card.querySelector("button, a[href*='/messaging/']");
        if (hasAction && card.querySelectorAll('h2').length <= 1) {
          const sec = card.closest('section');
          if (sec && main.contains(sec) && sec.querySelector('h1') === h1) card = sec;
          break;
        }
        card = card.parentElement;
      }
      if (!card || card === main) card = main.querySelector('section') || main;
      const isVis = (el) => {
        const st = window.getComputedStyle(el);
        if (st.display === 'none' || st.visibility === 'hidden') return false;
        const r = el.getBoundingClientRect();
        return r.width > 0 && r.height > 0;
      };
      const controls = Array.from(card.querySelectorAll('button, a')).filter(isVis);
      const msg = controls.find(el => {
        const t = (el.innerText || '').replace(/\\s+/g, ' ').trim().toLowerCase();
        const a = (el.getAttribute('aria-label') || '').toLowerCase();
        const h = (el.getAttribute('href') || '').toLowerCase();
        return t === 'message' || a.startsWith('message ') || a === 'message' || h.includes('/messaging/');
      });
      if (!msg) return { clicked: false };
      msg.scrollIntoView({ block: 'center' });
      msg.click();
      return { clicked: true, href: msg.getAttribute('href') || '' };
    }
    """)
    if not click_info.get("clicked"):
        return "skipped_no_connect", "Neither Connect nor Message button was available."

    page.wait_for_timeout(1500)

    # Read visible dialogs/overlays safely without strict-mode multi-element collisions (e.g. vjs-modal-dialog).
    visible_overlay_text = page.evaluate("""
    () => Array.from(document.querySelectorAll("div[role='dialog'], aside#msg-overlay, div.artdeco-modal"))
      .filter(el => {
        const st = window.getComputedStyle(el);
        const r = el.getBoundingClientRect();
        return st.display !== 'none' && st.visibility !== 'hidden' && r.width > 0 && r.height > 0;
      })
      .map(el => el.innerText || '')
      .join(' ')
      .toLowerCase()
    """)
    if "upgrade" in visible_overlay_text and "inmail" in visible_overlay_text and "credit" not in visible_overlay_text:
        return "skipped_no_connect", "Message requires upgrade / no free InMail available."

    subject_box = _first_visible([
        page.locator("input[name='subject']"),
        page.locator("input[placeholder*='Subject' i]"),
    ])
    body_box = _first_visible([
        page.locator("div.msg-form__contenteditable[contenteditable='true']"),
        page.locator("div.msg-form__contenteditable"),
        page.locator("aside#msg-overlay [contenteditable='true']"),
        page.locator("div[role='dialog'] [contenteditable='true']"),
        page.locator("div[role='textbox'][contenteditable='true']"),
        page.locator("textarea[name='message']"),
    ])
    if not body_box:
        return "skipped_no_connect", "Could not open InMail message composer."

    if subject_box:
        subject_box.fill(subject)

    try:
        body_box.scroll_into_view_if_needed(timeout=2000)
    except Exception:
        pass
    try:
        body_box.click(force=True, timeout=3000)
    except Exception:
        pass
    try:
        body_box.focus(timeout=2000)
        body_box.evaluate("el => el.focus()")
    except Exception:
        pass

    page.keyboard.press("Control+A")
    page.keyboard.press("Backspace")
    lines = body.split("\n")
    for idx, line in enumerate(lines):
        if line:
            page.keyboard.insert_text(line)
        if idx < len(lines) - 1:
            page.keyboard.press("Shift+Enter")
    page.keyboard.type(" ", delay=10)
    page.keyboard.press("Backspace")
    page.wait_for_timeout(500)

    if dry_run:
        return "dry_run", "Dry run: InMail composed without clicking Send."

    not_toggle = ":not(.msg-form__send-toggle):not([aria-expanded]):not([data-test-msg-ui-send-mode-toggle-presenter__button])"
    form_scope = body_box.locator("xpath=ancestor::form[1]")
    send_candidates = [
        page.locator(f"button.msg-form__send-button{not_toggle}"),
        page.locator(f"button.msg-form__send-btn{not_toggle}"),
        page.locator(f"div[role='dialog'] button[type='submit']{not_toggle}"),
        page.locator(f"button[aria-label='Send']{not_toggle}"),
        page.get_by_role("button", name="Send", exact=True),
    ]
    if form_scope.count() > 0:
        send_candidates = [
            form_scope.locator(f"button.msg-form__send-button{not_toggle}"),
            form_scope.locator(f"button.msg-form__send-btn{not_toggle}"),
            form_scope.locator(f"button[type='submit']{not_toggle}"),
            form_scope.get_by_role("button", name="Send", exact=True),
        ] + send_candidates

    send_btn = _first_visible(send_candidates)
    if send_btn:
        if send_btn.is_disabled():
            return "skipped_no_connect", "InMail Send button remained disabled."
        send_btn.click(timeout=5000)
        page.wait_for_timeout(1500)
        return "sent_inmail", "Sent Premium InMail to Follow-only high-match founder!"

    # Enter-to-Send fallback when Send button is hidden.
    try:
        body_box.focus(timeout=2000)
    except Exception:
        pass
    page.keyboard.press("Enter")
    for _ in range(8):
        page.wait_for_timeout(300)
        try:
            if (body_box.inner_text() or "").strip() == "":
                return "sent_inmail", "Sent Premium InMail via Enter-to-Send!"
        except Exception:
            pass
    return "skipped_no_connect", "InMail Send button was unavailable."


def run_cooldown(seconds: int) -> None:
    """Display a live countdown timer between profiles."""
    if seconds <= 0:
        return
    print(f"\nCooldown timer started ({seconds}s before next profile)...")
    for remaining in range(seconds, 0, -1):
        print(f"\r  Next profile in {remaining:3d}s... ", end="", flush=True)
        time.sleep(1)
    print("\r  Cooldown complete.              ")


def main() -> int:
    parser = argparse.ArgumentParser(description="LinkedIn Co-Founder internship outreach with local ML matching.")
    parser.add_argument("--dry-run", action="store_true", help="Score profiles and fill notes, but cancel before Send.")
    parser.add_argument("--connect-only", action="store_true", help="Free/non-Premium mode: send Connect without a note and disable InMail.")
    parser.add_argument("--no-llm", action="store_true", help="Skip Ollama/LM Studio and use built-in templates only.")
    args = parser.parse_args()

    config = load_config()
    if args.no_llm:
        config["llm_provider"] = "none"

    account_type = (config.get("account_type") or "free").strip().lower()
    is_connect_only = args.connect_only or account_type == "free" or not bool(config.get("send_note_with_connect", account_type == "premium"))

    seen_urls = load_seen_urls()
    cooldown = int(config.get("cooldown_seconds", 90))
    max_sends = int(config.get("max_profiles_per_run", 15))
    min_score = float(config.get("min_match_score", 40))
    require_active = bool(config.get("require_recent_activity", True))
    min_activity = float(config.get("min_activity_score", 0.75))
    enable_inmail = (not is_connect_only) and bool(config.get("enable_inmail_for_high_match", False))
    min_inmail_score = float(config.get("min_inmail_score", 65))
    max_inmails = int(config.get("max_inmails_per_run", 3))

    llm_backend = None if args.no_llm else detect_local_llm(config)
    print_llm_status_banner(llm_backend)
    print(f"Mode      : {'Free / Connect-only (no note, no InMail)' if is_connect_only else 'Premium (Connect + Note + InMail fallback)'}")

    ensure_playwright_temp_dir()
    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(PROFILE_DIR),
            headless=False,
            viewport={"width": 1360, "height": 900},
        )
        page = context.pages[0] if context.pages else context.new_page()

        print("Opening LinkedIn...")
        goto_safe(page, "https://www.linkedin.com/feed/", wait_selector="input[placeholder*='Search'], main")
        input("\nMake sure you are logged into LinkedIn in the browser window, then press [Enter] to start outreach... ")

        candidates = collect_profiles(page, config, seen_urls)
        if not candidates:
            print("\nNo new unseen candidates found.")
            context.close()
            return 0

        print(f"\nCollected {len(candidates)} candidate Co-Founders. Evaluating activity & ML skill match...")
        sent_count = 0
        inmail_count = 0

        for idx, prof in enumerate(candidates, start=1):
            if sent_count >= max_sends:
                print(f"\nReached max_profiles_per_run ({max_sends} sent). Stopping.")
                break

            print("\n" + "=" * 70)
            print(f"[Candidate {idx}/{len(candidates)} | Sent: {sent_count}/{max_sends}] {prof['name']}")
            print(f"Profile : {prof['profile_url']}")

            if idx > 1 and idx % 10 == 1:
                # Recycle the browser tab every 10 candidates to prevent Chromium renderer MemoryError.
                try:
                    fresh = context.new_page()
                    page.close()
                    page = fresh
                except Exception:
                    pass

            try:
                goto_safe(page, prof["profile_url"], wait_selector="main h1, main")
                ensure_logged_in(page)

                details = scrape_profile_details(page, fallback_headline=prof.get("headline", ""))
                headline = details.get("headline") or prof.get("headline", "")
                if headline:
                    print(f"Headline: {headline}")

                # 1. Country check FIRST (India only when configured).
                loc_ok, loc_label = is_allowed_location(
                    details.get("location", ""),
                    details.get("top_card_text", ""),
                    config,
                    headline=headline,
                    from_geo_search=bool(prof.get("from_geo_search", False)),
                )
                print(f"Location: {loc_label}")
                if not loc_ok:
                    print(f"Result  : [skipped_location] Outside {config.get('country_filter', 'allowed region')}.")
                    append_log("skipped_location", prof["name"], headline, prof["profile_url"], loc_label, 0.0, "", "")
                    continue

                # 2. Detect inactive people BEFORE running deep classification or LLM calls.
                act_score, act_label = score_activity(details.get("activity", ""))
                print(f"Activity: {act_label} (score={act_score:.2f})")

                match = score_profile(config, details)
                skills_str = ", ".join(match.matched_skills) if match.matched_skills else "none"

                if require_active and act_score < min_activity:
                    print(
                        f"ML Match: {match.score}% (Skills=[{skills_str}]) -> IGNORED because profile is inactive."
                    )
                    print(f"Result  : [skipped_inactive] Ignored inactive profile ({act_label}) despite {match.score}% match.")
                    append_log("skipped_inactive", prof["name"], headline, prof["profile_url"], "", match.score, act_label, skills_str)
                    continue

                # 3. Full-profile screening (rules + LLM when available) to skip interns, students & student founders.
                verdict = classify_candidate_profile(config, details, llm_backend=llm_backend)
                if not verdict.is_valid_target:
                    print(f"Profile : [{verdict.category}] {verdict.reason} (via {verdict.source})")
                    print(f"Result  : [{verdict.skip_status}] {verdict.reason}")
                    append_log(verdict.skip_status, prof["name"], headline, prof["profile_url"], verdict.reason[:200], match.score, act_label, skills_str)
                    continue
                print(f"Profile : [verified: {verdict.category}] {verdict.reason} (via {verdict.source})")

                print(
                    f"ML Match: {match.score}% (TF-IDF={match.tfidf_sim} | Skills=[{skills_str}] | Activity={match.activity_label})"
                )

                if match.score < min_score:
                    print(f"Result  : [skipped_low_match] Score {match.score}% < min_match_score ({min_score}%).")
                    append_log("skipped_low_match", prof["name"], headline, prof["profile_url"], "", match.score, match.activity_label, skills_str)
                    continue

                note = ""
                if not is_connect_only:
                    note = generate_custom_note(
                        config,
                        prof["name"],
                        match,
                        headline=headline,
                        about=details.get("about", ""),
                        llm_backend=llm_backend,
                    )
                    copy_to_clipboard(note)
                    print(f"Custom Note ({len(note)}/{MAX_NOTE_CHARS} chars): \"{note}\"")

                status, detail = send_connection_request(
                    page,
                    note,
                    dry_run=args.dry_run,
                    send_note=not is_connect_only,
                )
                logged_msg = note

                if status == "skipped_no_connect" and enable_inmail and match.score >= min_inmail_score and inmail_count < max_inmails:
                    subj, body = generate_inmail(
                        config,
                        prof["name"],
                        match,
                        headline=headline,
                        about=details.get("about", ""),
                        llm_backend=llm_backend,
                    )
                    print(f"Trying Premium InMail fallback (score {match.score}% >= {min_inmail_score}%)...")
                    inmail_status, inmail_detail = send_inmail_request(page, subj, body, dry_run=args.dry_run)
                    if inmail_status in ("sent_inmail", "dry_run"):
                        status, detail = inmail_status, inmail_detail
                        logged_msg = f"[{subj}] {body}"
                        if inmail_status == "sent_inmail":
                            inmail_count += 1

                print(f"Result  : [{status}] {detail}")
                append_log(status, prof["name"], headline, prof["profile_url"], logged_msg, match.score, match.activity_label, skills_str)

                if status in ("limit_reached", "challenge"):
                    print("Stopping safely due to LinkedIn limit or verification challenge.")
                    break

                if status in ("sent", "sent_no_note", "sent_inmail", "dry_run"):
                    sent_count += 1
                    if sent_count < max_sends and idx < len(candidates) and status != "dry_run":
                        run_cooldown(cooldown)
            except PlaywrightError as exc:
                msg = str(exc)
                if "closed" in msg.lower() or type(exc).__name__ == "TargetClosedError":
                    print("\nBrowser window/connection was closed. Stopping cleanly.")
                    break
                print(f"Result  : [error] Skipping candidate due to Playwright error: {exc}")
                append_log("error", prof["name"], prof.get("headline", ""), prof["profile_url"], msg[:200])
            except Exception as exc:
                msg = str(exc)
                if "closed" in msg.lower():
                    print("\nBrowser connection closed. Stopping cleanly.")
                    break
                print(f"Result  : [error] Skipping candidate due to unexpected error: {exc}")
                append_log("error", prof["name"], prof.get("headline", ""), prof["profile_url"], msg[:200])

        print(f"\nDone! Sent {sent_count} requests. History saved to: {LOG_PATH}")
        try:
            context.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
