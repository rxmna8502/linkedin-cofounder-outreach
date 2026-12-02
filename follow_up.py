"""Send a detailed follow-up DM to Co-Founders who accepted your connection request."""

from __future__ import annotations

import argparse
import csv
import sys

from playwright.sync_api import Error as PlaywrightError, Page, sync_playwright

from matcher import generate_followup_dm
from outreach import (
    LOG_PATH,
    PROFILE_DIR,
    _first_visible,
    append_log,
    copy_to_clipboard,
    ensure_logged_in,
    goto_safe,
    load_config,
    run_cooldown,
)


def load_followup_targets() -> list[dict[str, str]]:
    """Return sent profiles from outreach_log.csv that haven't received a follow-up DM yet."""
    if not LOG_PATH.exists():
        return []
    sent_rows: dict[str, dict[str, str]] = {}
    already_followed_up: set[str] = set()

    with LOG_PATH.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            url = (row.get("profile_url") or "").strip()
            status = (row.get("status") or "").strip()
            if not url:
                continue
            if status == "followed_up":
                already_followed_up.add(url)
            elif status in ("sent", "sent_no_note") and url not in sent_rows:
                sent_rows[url] = row

    return [row for url, row in sent_rows.items() if url not in already_followed_up]


def is_first_degree_connection(page: Page) -> bool:
    """Return True if the profile's top card shows 1st-degree connection status."""
    js = """
    () => {
      const main = document.querySelector('main') || document.body;
      const h1 = main.querySelector('h1');
      const card = (h1 && (h1.closest('section') || h1.parentElement?.parentElement)) || main;
      const txt = (card.innerText || '');
      if (/\\bPending\\b/i.test(txt)) return false;
      return /\\b1st\\b/.test(txt);
    }
    """
    try:
        return bool(page.evaluate(js))
    except Exception:
        return False


def send_followup_dm(page: Page, dm_text: str, dry_run: bool = False) -> tuple[str, str]:
    """Open the profile's Message box and send a follow-up DM if no reply/DM was already sent."""
    top_card = page.locator("main section").filter(has=page.locator("h1")).first
    if top_card.count() == 0:
        top_card = page.locator("main").first

    msg_btn = _first_visible([
        top_card.locator("button[aria-label*='Message' i]"),
        top_card.locator("a[aria-label*='Message' i]"),
        top_card.locator("button:has-text('Message')"),
        top_card.locator("a:has-text('Message')"),
    ])
    if not msg_btn:
        return "not_connected_or_no_msg", "Message button not available."

    msg_btn.click(timeout=5000)
    page.wait_for_timeout(1500)

    # Check if an earlier DM conversation already exists beyond the initial invite note.
    existing_events = page.locator("div.msg-s-message-list__event, li.msg-s-message-list__event")
    if existing_events.count() > 1:
        return "already_messaged", "Conversation already has messages; skipping to avoid double-texting."

    body_box = _first_visible([
        page.locator("div.msg-form__contenteditable[contenteditable='true']"),
        page.locator("div[role='textbox'][contenteditable='true']"),
        page.locator("textarea[name='message']"),
    ])
    if not body_box:
        return "failed_no_msg_box", "Could not find the LinkedIn message input box."

    body_box.click(timeout=3000)
    try:
        body_box.fill(dm_text)
    except Exception:
        page.keyboard.type(dm_text, delay=8)
    page.wait_for_timeout(500)

    if dry_run:
        return "dry_run", "Dry run: Follow-up DM filled without clicking Send."

    send_btn = _first_visible([
        page.locator("button.msg-form__send-button"),
        page.locator("button[type='submit']:has-text('Send')"),
    ])
    if not send_btn or send_btn.is_disabled():
        return "failed_send_disabled", "Follow-up Send button unavailable or disabled."

    send_btn.click(timeout=5000)
    page.wait_for_timeout(1500)
    return "followed_up", "Follow-up DM sent!"


def main() -> int:
    parser = argparse.ArgumentParser(description="Send follow-up DMs to accepted Co-Founders.")
    parser.add_argument("--dry-run", action="store_true", help="Preview follow-up DMs without clicking Send.")
    args = parser.parse_args()

    config = load_config()
    cooldown = int(config.get("cooldown_seconds", 90))
    targets = load_followup_targets()

    if not targets:
        print("No sent profiles waiting for follow-up in outreach_log.csv.")
        return 0

    print(f"Found {len(targets)} sent profiles to check for acceptance.")

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(PROFILE_DIR),
            headless=False,
            viewport={"width": 1360, "height": 900},
        )
        page = context.pages[0] if context.pages else context.new_page()
        goto_safe(page, "https://www.linkedin.com/feed/", wait_selector="main")
        input("\nMake sure you are logged into LinkedIn, then press [Enter] to check accepted connections... ")

        sent_dms = 0
        for idx, row in enumerate(targets, start=1):
            name = row.get("name", "Founder")
            headline = row.get("headline", "")
            url = row["profile_url"]
            print(f"\n[{idx}/{len(targets)}] Checking {name} ({url})")

            try:
                goto_safe(page, url, wait_selector="main h1, main")
                ensure_logged_in(page)

                if not is_first_degree_connection(page):
                    print("  Status: Still pending / not 1st-degree yet. Skipping.")
                    continue

                dm_text = generate_followup_dm(
                    config,
                    name,
                    headline,
                    matched_skills_csv=row.get("matched_skills", ""),
                )
                copy_to_clipboard(dm_text)
                print(f"  Accepted! Sending follow-up DM:\n  ---\n  {dm_text}\n  ---")

                status, detail = send_followup_dm(page, dm_text, dry_run=args.dry_run)
                print(f"  Result: [{status}] {detail}")
                if status in ("followed_up", "already_messaged"):
                    append_log("followed_up", name, headline, url, dm_text)

                if status == "followed_up":
                    sent_dms += 1
                    if idx < len(targets):
                        run_cooldown(cooldown)
            except PlaywrightError as exc:
                if "closed" in str(exc).lower():
                    print("\nBrowser closed. Stopping.")
                    break
                print(f"  Error: {exc}")

        print(f"\nDone! Sent {sent_dms} follow-up DMs.")
        try:
            context.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
