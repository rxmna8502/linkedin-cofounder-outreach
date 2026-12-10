"""Send a detailed follow-up DM to Co-Founders who accepted your connection request."""

from __future__ import annotations

import argparse
import csv
import sys
import time

from playwright.sync_api import Error as PlaywrightError, Frame, Locator, Page, sync_playwright

from local_llm import detect_local_llm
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
      let card = h1 ? h1.parentElement : null;
      while (card && card !== main) {
        if (card.querySelector('button, a') && card.querySelectorAll('h2').length <= 1) {
          const sec = card.closest('section');
          if (sec && main.contains(sec) && sec.querySelector('h1') === h1) card = sec;
          break;
        }
        card = card.parentElement;
      }
      if (!card || card === main) card = main.querySelector('section') || main;
      const txt = (card.innerText || '');
      if (/\\bPending\\b/i.test(txt)) return false;
      return /\\b1st\\b/.test(txt);
    }
    """
    try:
        return bool(page.evaluate(js))
    except Exception:
        return False


def _close_open_chat_overlays(page: Page) -> None:
    """Close any already-open LinkedIn chat bubbles so we target the right recipient."""
    close_btns = page.locator(
        "aside#msg-overlay button[data-control-name='overlay.close_conversation_window'], "
        "aside#msg-overlay button[aria-label*='Close your conversation' i]"
    )
    try:
        for i in range(close_btns.count() - 1, -1, -1):
            btn = close_btns.nth(i)
            if btn.is_visible():
                btn.click(timeout=2000)
                page.wait_for_timeout(300)
    except Exception:
        pass


def _click_top_card_message_button(page: Page) -> dict:
    """Walk from h1 to the profile top card and click its Message button/link."""
    js = """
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

      const isVisible = (el) => {
        if (!el) return false;
        const st = window.getComputedStyle(el);
        if (st.display === 'none' || st.visibility === 'hidden') return false;
        const r = el.getBoundingClientRect();
        return r.width > 0 && r.height > 0;
      };

      const describe = (el) => ({
        tag: el.tagName,
        text: (el.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 60),
        aria: el.getAttribute('aria-label') || '',
        href: el.getAttribute('href') || '',
      });

      const controls = Array.from(card.querySelectorAll('button, a')).filter(isVisible);
      const visibleControls = controls.map(describe);

      const msg = controls.find(el => {
        const t = (el.innerText || '').replace(/\\s+/g, ' ').trim().toLowerCase();
        const a = (el.getAttribute('aria-label') || '').toLowerCase();
        const h = (el.getAttribute('href') || '').toLowerCase();
        return (
          t === 'message' ||
          a.startsWith('message ') ||
          a === 'message' ||
          h.includes('/messaging/')
        );
      });

      if (!msg) {
        return { clicked: false, visibleControls };
      }
      msg.scrollIntoView({ block: 'center' });
      msg.click();
      return { clicked: true, target: describe(msg), visibleControls };
    }
    """
    return page.evaluate(js)


def _find_message_box_anywhere(page: Page) -> tuple[Page | Frame, Locator] | tuple[None, None]:
    """Search main page and all frames for a visible LinkedIn message composer."""
    selectors = [
        "div.msg-form__contenteditable[contenteditable='true']",
        "div.msg-form__contenteditable",
        "div[aria-label*='Write a message' i][contenteditable='true']",
        "div[aria-label*='Write a message' i]",
        "aside#msg-overlay [contenteditable='true']",
        "aside#msg-overlay [role='textbox']",
        "div[role='dialog'] [contenteditable='true']",
        "div[role='dialog'] [role='textbox']",
        "main [contenteditable='true']",
        "div[contenteditable='true'][role='textbox']",
        "textarea[name='message']",
        "[contenteditable='true']:not([aria-label*='Search' i])",
    ]
    roots: list[Page | Frame] = [page] + [f for f in page.frames if f != page.main_frame]
    for root in roots:
        for sel in selectors:
            loc = root.locator(sel)
            try:
                cnt = loc.count()
                for i in range(cnt):
                    item = loc.nth(i)
                    if item.is_visible():
                        return root, item
            except Exception:
                continue
    return None, None


def _type_multiline_safely(page: Page, box: Locator, text: str) -> None:
    """Focus and type multiline text using Shift+Enter (bypassing LinkedIn placeholder overlays)."""
    try:
        box.scroll_into_view_if_needed(timeout=2000)
    except Exception:
        pass
    try:
        box.click(force=True, timeout=3000)
    except Exception:
        pass
    # Always call focus() AFTER force-click so an overlapping placeholder div cannot steal focus.
    try:
        box.focus(timeout=2000)
    except Exception:
        pass
    try:
        box.evaluate("el => el.focus()")
    except Exception:
        pass
    page.keyboard.press("Control+A")
    page.keyboard.press("Backspace")
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        if line:
            page.keyboard.insert_text(line)
        if idx < len(lines) - 1:
            page.keyboard.press("Shift+Enter")
    page.keyboard.type(" ", delay=10)
    page.keyboard.press("Backspace")


def send_followup_dm(page: Page, dm_text: str, dry_run: bool = False) -> tuple[str, str]:
    """Open the profile's Message box and send a follow-up DM if no reply/DM was already sent."""
    _close_open_chat_overlays(page)

    pages_before = len(page.context.pages)
    click_info = _click_top_card_message_button(page)
    if not click_info.get("clicked"):
        return "not_connected_or_no_msg", f"Message button not found. Top controls={click_info.get('visibleControls')}"

    active_page = page
    body_box = None
    body_root = None

    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline:
        if len(page.context.pages) > pages_before:
            active_page = page.context.pages[-1]
        body_root, body_box = _find_message_box_anywhere(active_page)
        if body_box:
            break
        page.wait_for_timeout(300)

    # Fallback: if Message was an <a href="/messaging/..."> link that didn't open an overlay, navigate directly.
    href = (click_info.get("target") or {}).get("href", "")
    if not body_box and "/messaging/" in href:
        full_url = href if href.startswith("http") else f"https://www.linkedin.com{href}"
        goto_safe(active_page, full_url, wait_selector="[contenteditable='true'], textarea")
        deadline2 = time.monotonic() + 5.0
        while time.monotonic() < deadline2:
            body_root, body_box = _find_message_box_anywhere(active_page)
            if body_box:
                break
            active_page.wait_for_timeout(300)

    if not body_box or body_root is None:
        diag = {}
        try:
            diag = active_page.evaluate("""
            () => ({
              url: location.href,
              frames: window.frames.length,
              editables: Array.from(document.querySelectorAll("[contenteditable], textarea, [role='textbox']")).slice(0, 10).map(e => ({
                tag: e.tagName, ce: e.getAttribute('contenteditable'), role: e.getAttribute('role'),
                aria: e.getAttribute('aria-label') || '', cls: (e.className || '').toString().slice(0, 50),
                vis: e.offsetWidth + 'x' + e.offsetHeight
              }))
            })
            """)
        except Exception:
            pass
        return (
            "failed_no_msg_box",
            f"Could not find message input box. clicked={click_info.get('target')} | diag={diag}",
        )

    # Scope event check to the active conversation container, not unrelated overlays.
    convo = active_page.locator("div.msg-overlay-conversation-bubble:visible, div.msg-s-message-list-container:visible").last
    before_events = 0
    if convo.count() > 0:
        existing_events = convo.locator("div.msg-s-message-list__event, li.msg-s-message-list__event")
        before_events = existing_events.count()
        if before_events > 1:
            return "already_messaged", "Conversation already has messages; skipping to avoid double-texting."

    _type_multiline_safely(active_page, body_box, dm_text)
    active_page.wait_for_timeout(500)

    if dry_run:
        return "dry_run", "Dry run: Follow-up DM filled without clicking Send."

    form_scope = body_box.locator("xpath=ancestor::form[1]")
    not_toggle = ":not(.msg-form__send-toggle):not([aria-expanded]):not([data-test-msg-ui-send-mode-toggle-presenter__button])"
    send_candidates = [
        body_root.locator(f"button.msg-form__send-button{not_toggle}"),
        body_root.locator(f"button.msg-form__send-btn{not_toggle}"),
        body_root.locator(f"div[role='dialog'] button[type='submit']{not_toggle}"),
        body_root.locator(f"button[aria-label='Send']{not_toggle}"),
        body_root.locator(f"button[aria-label='Send message']{not_toggle}"),
        body_root.get_by_role("button", name="Send", exact=True),
    ]
    if form_scope.count() > 0:
        send_candidates = [
            form_scope.locator(f"button.msg-form__send-button{not_toggle}"),
            form_scope.locator(f"button.msg-form__send-btn{not_toggle}"),
            form_scope.locator(f"button[type='submit']{not_toggle}"),
            form_scope.locator(f"button[aria-label='Send']{not_toggle}"),
            form_scope.locator(f"button[aria-label='Send message']{not_toggle}"),
            form_scope.get_by_role("button", name="Send", exact=True),
        ] + send_candidates

    send_btn = _first_visible(send_candidates)
    if send_btn:
        if send_btn.is_disabled():
            return "failed_send_disabled", "Follow-up Send button remained disabled after typing."
        send_btn.click(timeout=5000)
        active_page.wait_for_timeout(1500)
    else:
        # LinkedIn's "Press Enter to Send" mode hides the Send button completely.
        try:
            body_box.focus(timeout=2000)
        except Exception:
            pass
        active_page.keyboard.press("Enter")
        sent_ok = False
        for _ in range(8):
            active_page.wait_for_timeout(300)
            try:
                remaining_txt = (body_box.inner_text() or "").strip()
            except Exception:
                remaining_txt = ""
            after_events = (
                convo.locator("div.msg-s-message-list__event, li.msg-s-message-list__event").count()
                if convo.count() > 0
                else 0
            )
            if remaining_txt == "" or after_events > before_events:
                sent_ok = True
                break
        if not sent_ok:
            btns_diag = []
            try:
                btns_diag = body_box.evaluate("""el => {
                  const scope = el.closest('form') || el.closest('.msg-overlay-conversation-bubble') || document.querySelector('aside#msg-overlay') || document.body;
                  return Array.from(scope.querySelectorAll('button')).slice(0, 12).map(b => ({
                    text: (b.innerText || '').trim().slice(0, 30),
                    aria: b.getAttribute('aria-label') || '',
                    type: b.getAttribute('type') || '',
                    cls: (b.className || '').toString().slice(0, 40),
                    vis: b.offsetWidth + 'x' + b.offsetHeight
                  }));
                }""")
            except Exception:
                pass
            return "failed_no_send", f"DM filled, no Send button found & Enter did not clear box (URL={active_page.url}) | Buttons={btns_diag}"

    if active_page != page:
        try:
            active_page.close()
        except Exception:
            pass

    return "followed_up", "Follow-up DM sent!"


def main() -> int:
    parser = argparse.ArgumentParser(description="Send follow-up DMs to accepted Co-Founders.")
    parser.add_argument("--dry-run", action="store_true", help="Preview follow-up DMs without clicking Send.")
    parser.add_argument("--no-llm", action="store_true", help="Skip Ollama/LM Studio and use built-in templates only.")
    args = parser.parse_args()

    config = load_config()
    if args.no_llm:
        config["llm_provider"] = "none"
    llm_backend = None if args.no_llm else detect_local_llm(config)
    if llm_backend:
        print(f"Local LLM : {llm_backend[0]} ({llm_backend[2]})")
    else:
        print("Local LLM : not running (using built-in natural templates)")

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
                    llm_backend=llm_backend,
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
