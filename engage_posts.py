"""Find LinkedIn posts matching your stream/skills and post thoughtful, relevant comments."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus

from playwright.sync_api import Error as PlaywrightError, Locator, Page, sync_playwright

from follow_up import _type_multiline_safely
from local_llm import detect_local_llm
from matcher import generate_post_comment, score_profile
from outreach import (
    BASE_DIR,
    PROFILE_DIR,
    _first_visible,
    _scroll_by,
    copy_to_clipboard,
    ensure_logged_in,
    goto_safe,
    load_config,
    normalize_profile_url,
    run_cooldown,
)

COMMENT_LOG_PATH = BASE_DIR / "comment_log.csv"


def load_commented_keys() -> set[str]:
    """Return post keys already commented on or skipped in comment_log.csv."""
    if not COMMENT_LOG_PATH.exists():
        return set()
    with COMMENT_LOG_PATH.open("r", encoding="utf-8", newline="") as f:
        return {
            (row.get("post_key") or "").strip()
            for row in csv.DictReader(f)
            if (row.get("post_key") or "").strip()
            and row.get("status") in ("commented", "skipped_low_match", "skipped_user")
        }


def append_comment_log(
    status: str,
    post_key: str,
    post_url: str,
    author: str,
    match_score: float,
    matched_skills: str,
    comment_text: str,
) -> None:
    """Append a post engagement record to comment_log.csv."""
    exists = COMMENT_LOG_PATH.exists()
    with COMMENT_LOG_PATH.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp_utc",
                "status",
                "match_score",
                "matched_skills",
                "author",
                "post_url",
                "post_key",
                "comment_text",
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "status": status,
                "match_score": match_score,
                "matched_skills": matched_skills,
                "author": author,
                "post_url": post_url,
                "post_key": post_key,
                "comment_text": comment_text,
            }
        )


def extract_posts_from_search(page: Page) -> list[dict[str, str]]:
    """Extract author, headline, post URL/URN, and body text from LinkedIn Content search."""
    js = """
    () => {
      const root = document.querySelector('main') || document.body;
      const cards = Array.from(root.querySelectorAll(
        "div.feed-shared-update-v2, div[data-urn*='activity'], li.artdeco-card, div[role='listitem']"
      ));
      const results = [];
      const seen = new Set();

      for (const card of cards) {
        const raw = (card.innerText || '').trim();
        if (!raw || raw.length < 40) continue;
        if (/^promoted\\b/i.test(raw) || /\\bpromoted\\b/i.test(raw.split('\\n').slice(0, 4).join(' '))) {
          continue;
        }

        const actorLink = card.querySelector("a[href*='/in/']");
        if (!actorLink) continue;
        const actorHref = actorLink.getAttribute('href') || '';
        let authorUrl = '';
        try {
          const u = new URL(actorHref, 'https://www.linkedin.com');
          const p = u.pathname.replace(/\\/+$/, '');
          if (p.startsWith('/in/') && p !== '/in/me') authorUrl = 'https://www.linkedin.com' + p;
        } catch {}

        const lines = raw.split('\\n').map(s => s.trim()).filter(Boolean);
        const author = (lines.find(l => l.length >= 2 && l.length <= 60 && !/^(Feed post|Follow|Connect)$/i.test(l)) || '').split('•')[0].trim();
        if (!author || author.toLowerCase() === 'linkedin member') continue;

        const headerLines = lines.slice(0, 5);
        const headline = headerLines.find(l => l !== author && l.length >= 8 && !/^\\d+[hdwmy]$/i.test(l)) || '';

        // Find post URN or direct post URL.
        const urnHolder = card.closest('[data-urn]') || card.querySelector('[data-urn]');
        const urn = (card.getAttribute('data-urn') || (urnHolder ? urnHolder.getAttribute('data-urn') : '') || '').trim();
        let postUrl = '';
        const postLink = card.querySelector("a[href*='/feed/update/'], a[href*='/posts/']");
        if (postLink) {
          try {
            const pu = new URL(postLink.getAttribute('href') || '', 'https://www.linkedin.com');
            postUrl = 'https://www.linkedin.com' + pu.pathname;
          } catch {}
        }
        if (!postUrl && urn.startsWith('urn:li:activity:')) {
          postUrl = 'https://www.linkedin.com/feed/update/' + urn + '/';
        }

        // Extract main post commentary.
        const descEl = card.querySelector(".feed-shared-update-v2__description, .update-components-text, div[dir='ltr']");
        const postText = ((descEl ? descEl.innerText : '') || lines.slice(3).join(' '))
          .replace(/\\s+/g, ' ')
          .trim()
          .slice(0, 1400);

        if (postText.length < 30) continue;
        const postKey = postUrl || (authorUrl + '::' + postText.slice(0, 45));
        if (seen.has(postKey)) continue;
        seen.add(postKey);

        results.push({
          author,
          headline: headline.slice(0, 180),
          author_url: authorUrl,
          post_url: postUrl,
          post_key: postKey,
          post_text: postText,
        });
      }
      return results;
    }
    """
    return page.evaluate(js)


def post_comment_on_page(
    page: Page,
    comment_text: str,
    *,
    like_post: bool = False,
    dry_run: bool = False,
) -> tuple[str, str]:
    """Open the comment box on an individual LinkedIn post page, type, and submit."""
    if like_post and not dry_run:
        like_btn = _first_visible([
            page.locator("main button[aria-label*='React Like' i]:not([aria-pressed='true'])"),
            page.locator("main button[aria-label='Like']:not([aria-pressed='true'])"),
        ])
        if like_btn:
            try:
                like_btn.click(timeout=3000)
                page.wait_for_timeout(400)
            except Exception:
                pass

    # Open/reveal the comment box if collapsed.
    comment_open_btn = _first_visible([
        page.locator("main button[aria-label='Comment']"),
        page.locator("main button:has-text('Comment')"),
    ])
    if comment_open_btn:
        try:
            comment_open_btn.click(timeout=3000)
            page.wait_for_timeout(700)
        except Exception:
            pass

    box = None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        box = _first_visible([
            page.locator("main form.comments-comment-box__form [contenteditable='true']"),
            page.locator("main div.comments-comment-box [contenteditable='true']"),
            page.locator("main div[aria-label*='Add a comment' i][contenteditable='true']"),
            page.locator("main div[role='textbox'][contenteditable='true']"),
            page.locator("main [contenteditable='true']"),
        ])
        if box:
            break
        page.wait_for_timeout(250)

    if not box:
        return "failed_no_comment_box", f"Could not find comment input box (URL={page.url})."

    _type_multiline_safely(page, box, comment_text)
    page.wait_for_timeout(500)

    if dry_run:
        return "dry_run", "Dry run: Comment typed cleanly without clicking Post."

    form_scope = box.locator("xpath=ancestor::form[1]")
    submit_candidates: list[Locator] = [
        page.locator("main button.comments-comment-box__submit-button--cr"),
        page.locator("main button.comments-comment-box__submit-button"),
        page.locator("main button[type='submit']:has-text('Post')"),
        page.locator("main button[type='submit']:has-text('Comment')"),
        page.locator("main").get_by_role("button", name="Post", exact=True),
        page.locator("main").get_by_role("button", name="Comment", exact=True),
    ]
    if form_scope.count() > 0:
        submit_candidates = [
            form_scope.locator("button.comments-comment-box__submit-button--cr"),
            form_scope.locator("button.comments-comment-box__submit-button"),
            form_scope.locator("button[type='submit']"),
            form_scope.get_by_role("button", name="Post", exact=True),
            form_scope.get_by_role("button", name="Comment", exact=True),
        ] + submit_candidates

    submit_btn = _first_visible(submit_candidates)
    if not submit_btn:
        return "failed_no_submit", f"Comment typed, but submit button not found (URL={page.url})."
    if submit_btn.is_disabled():
        return "failed_submit_disabled", "Comment submit button stayed disabled after typing."

    submit_btn.click(timeout=5000)
    page.wait_for_timeout(1500)
    return "commented", "Comment posted!"


def main() -> int:
    parser = argparse.ArgumentParser(description="Find stream-relevant LinkedIn posts and comment thoughtfully.")
    parser.add_argument("--dry-run", action="store_true", help="Score posts and type comments, but do not submit.")
    parser.add_argument("--auto", action="store_true", help="Auto-post without prompting per post (still capped at max_comments_per_run).")
    parser.add_argument("--like", action="store_true", help="Also Like each post you comment on.")
    parser.add_argument("--no-llm", action="store_true", help="Skip Ollama/LM Studio and use built-in comment templates.")
    args = parser.parse_args()

    config = load_config()
    if args.no_llm:
        config["llm_provider"] = "none"

    llm_backend = None if args.no_llm else detect_local_llm(config)
    print(f"Local LLM : {f'{llm_backend[0]} ({llm_backend[2]})' if llm_backend else 'not running (using built-in natural templates)'}")

    queries = [q.strip() for q in config.get("comment_queries", []) if q.strip()] or [
        "AI startup building India",
        "LLM Python FastAPI",
    ]
    source_mode = (config.get("comment_source") or "feed_and_search").strip().lower()
    min_score = float(config.get("min_comment_match_score", 40))
    max_comments = int(config.get("max_comments_per_run", 5))
    cooldown = int(config.get("cooldown_seconds", 90))
    like_post = args.like or bool(config.get("like_on_comment", True))
    seen_keys = load_commented_keys()

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(PROFILE_DIR),
            headless=False,
            viewport={"width": 1360, "height": 900},
        )
        page = context.pages[0] if context.pages else context.new_page()
        goto_safe(page, "https://www.linkedin.com/feed/", wait_selector="main")
        input("\nMake sure you are logged into LinkedIn, then press [Enter] to scan relevant posts... ")

        posts: list[dict[str, str]] = []
        seen_run = set(seen_keys)

        if source_mode in ("feed", "feed_and_search"):
            print("\nScanning your Home Feed for stream-matched posts...")
            for _ in range(5):
                _scroll_by(page, 1600)
                page.wait_for_timeout(900)
            feed_posts = extract_posts_from_search(page)
            print(f"Extracted {len(feed_posts)} posts from your Home Feed.")
            for item in feed_posts:
                if len(posts) >= max_comments * 4:
                    break
                if item["post_key"] not in seen_run and item.get("post_url"):
                    seen_run.add(item["post_key"])
                    posts.append(item)

        if source_mode in ("search", "feed_and_search"):
            for q in queries:
                if len(posts) >= max_comments * 4:
                    break
                url = f"https://www.linkedin.com/search/results/content/?keywords={quote_plus(q)}&sortBy=%22date_posted%22"
                print(f"\nScanning stream posts for '{q}': {url}")
                goto_safe(page, url, wait_selector="main a[href*='/in/']")
                ensure_logged_in(page)
                for _ in range(5):
                    _scroll_by(page, 1600)
                    page.wait_for_timeout(900)
                found = extract_posts_from_search(page)
                print(f"Extracted {len(found)} posts for '{q}'.")
                for item in found:
                    if item["post_key"] not in seen_run and item.get("post_url"):
                        seen_run.add(item["post_key"])
                        posts.append(item)

        if not posts:
            print("\nNo new posts with direct URLs found.")
            try:
                context.close()
            except Exception:
                pass
            return 0

        print(f"\nCollected {len(posts)} candidate posts. Filtering for >= {min_score}% stream match...")
        posted_count = 0

        for idx, post in enumerate(posts, start=1):
            if posted_count >= max_comments:
                print(f"\nReached max_comments_per_run ({max_comments}). Stopping.")
                break

            match = score_profile(
                config,
                {
                    "headline": post["headline"],
                    "about": post["post_text"],
                    "experience": "",
                    "activity": "posted 1d ago",
                },
            )
            skills_str = ", ".join(match.matched_skills) if match.matched_skills else "none"
            print("\n" + "=" * 70)
            print(f"[Post {idx}/{len(posts)} | Posted: {posted_count}/{max_comments}] {post['author']}")
            print(f"Post URL : {post['post_url']}")
            print(f"Snippet  : {post['post_text'][:180]}...")
            print(f"ML Match : {match.score}% (Skills=[{skills_str}])")

            if match.score < min_score:
                print(f"Result   : [skipped_low_match] {match.score}% < {min_score}%.")
                append_comment_log("skipped_low_match", post["post_key"], post["post_url"], post["author"], match.score, skills_str, "")
                continue

            draft = generate_post_comment(
                config,
                post["author"],
                post["headline"],
                post["post_text"],
                match,
                llm_backend=llm_backend,
            )
            copy_to_clipboard(draft)
            print(f"Draft ({len(draft)} chars): \"{draft}\"")

            if not args.auto and not args.dry_run:
                choice = input("\nPress [Enter] to post comment, [s] to skip, or [q] to quit: ").strip().lower()
                if choice == "q":
                    print("Stopped by user.")
                    break
                if choice == "s":
                    append_comment_log("skipped_user", post["post_key"], post["post_url"], post["author"], match.score, skills_str, draft)
                    continue

            try:
                goto_safe(page, post["post_url"], wait_selector="main")
                ensure_logged_in(page)
                status, detail = post_comment_on_page(page, draft, like_post=like_post, dry_run=args.dry_run)
                print(f"Result   : [{status}] {detail}")
                append_comment_log(status, post["post_key"], post["post_url"], post["author"], match.score, skills_str, draft)

                if status == "commented":
                    posted_count += 1
                    if posted_count < max_comments and idx < len(posts):
                        run_cooldown(cooldown)
            except PlaywrightError as exc:
                if "closed" in str(exc).lower():
                    print("\nBrowser closed. Stopping.")
                    break
                print(f"Result   : [error] {exc}")

        print(f"\nDone! Posted {posted_count} comments. Log saved to: {COMMENT_LOG_PATH}")
        try:
            context.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
