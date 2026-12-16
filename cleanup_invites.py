"""Withdraw stale unanswered LinkedIn connection invitations older than N days."""

from __future__ import annotations

import argparse
import re
import sys

from playwright.sync_api import sync_playwright

from outreach import PROFILE_DIR, _scroll_by, ensure_logged_in, ensure_playwright_temp_dir, goto_safe, load_config

SENT_INVITES_URL = "https://www.linkedin.com/mynetwork/invitation-manager/sent/"


def parse_age_days(text: str) -> int | None:
    """Parse 'Sent 3 weeks ago', 'Sent 1 month ago', 'Sent 12 days ago' into approximate days."""
    lower = text.lower()
    m = re.search(r"sent\s+(\d+)\s+(hour|hours|day|days|week|weeks|month|months|year|years)\s+ago", lower)
    if not m:
        if "yesterday" in lower:
            return 1
        if "today" in lower or "just now" in lower or "minute" in lower:
            return 0
        return None
    n = int(m.group(1))
    unit = m.group(2)
    if unit.startswith("hour"):
        return 0
    if unit.startswith("day"):
        return n
    if unit.startswith("week"):
        return n * 7
    if unit.startswith("month"):
        return n * 30
    if unit.startswith("year"):
        return n * 365
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Withdraw stale unanswered LinkedIn invitations.")
    parser.add_argument("--days", type=int, default=None, help="Withdraw invites older than N days (default from config.json).")
    parser.add_argument("--dry-run", action="store_true", help="List stale invites without withdrawing them.")
    args = parser.parse_args()

    config = load_config()
    cutoff_days = args.days if args.days is not None else int(config.get("withdraw_after_days", 21))

    ensure_playwright_temp_dir()
    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(PROFILE_DIR),
            headless=False,
            viewport={"width": 1360, "height": 900},
        )
        page = context.pages[0] if context.pages else context.new_page()

        print(f"Opening Sent Invitations (cutoff: >= {cutoff_days} days)...")
        goto_safe(page, SENT_INVITES_URL, wait_selector="main")
        ensure_logged_in(page)
        input("\nMake sure your Sent Invitations list is visible, then press [Enter] to scan... ")

        for _ in range(4):
            _scroll_by(page, 1200)
            page.wait_for_timeout(700)

        cards = page.locator("main li.invitation-card, main div[role='listitem'], main ul > li")
        count = cards.count()
        print(f"Found {count} invitation rows.")

        withdrawn = 0
        # Iterate backwards when withdrawing so DOM indices don't shift.
        for i in range(count - 1, -1, -1):
            card = cards.nth(i)
            try:
                txt = " ".join((card.inner_text() or "").split())
            except Exception:
                continue
            age = parse_age_days(txt)
            if age is None or age < cutoff_days:
                continue

            name_line = (card.inner_text() or "").splitlines()[0].strip()
            if args.dry_run:
                print(f"[DRY RUN] Would withdraw: {name_line} (age ~{age}d)")
                continue

            btn = card.locator("button:has-text('Withdraw')").first
            if btn.count() == 0:
                continue
            btn.click(timeout=4000)
            page.wait_for_timeout(700)

            confirm = page.locator("div[role='dialog'] button:has-text('Withdraw'), div.artdeco-modal button:has-text('Withdraw')").first
            if confirm.count() > 0 and confirm.is_visible():
                confirm.click(timeout=4000)
                page.wait_for_timeout(900)
            withdrawn += 1
            print(f"Withdrew: {name_line} (age ~{age}d)")

        print(f"\nDone! {'Previewed' if args.dry_run else 'Withdrew'} stale invitations (total withdrawn: {withdrawn}).")
        try:
            context.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
