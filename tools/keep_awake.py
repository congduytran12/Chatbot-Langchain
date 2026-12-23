"""Wake Streamlit Community Cloud apps that have gone to sleep.

Community Cloud puts an app to sleep after 12 hours without a visitor. A plain HTTP request does not count as
a visit (the page answers 200 whether the app sleeps or not): only a browser that runs the page's JavaScript
opens the connection the app needs. So this script opens each URL in headless Chromium and, when the page shows
the sleep screen, clicks "Yes, get this app back up!" and waits until the app itself is on screen.

    python tools/keep_awake.py https://my-app.streamlit.app [more urls ...]

Exit status: 0 if every app is awake at the end, 1 if one is not, so that a scheduled run shows up as failed.
Environment: CHROME_PATH uses that Chrome/Chromium instead of the one Playwright installs.
"""
import argparse
import os
import re
import sys
import time

WAKE_BUTTON = re.compile(r"get this app back up", re.I)
APP_ROOT = '[data-testid="stApp"]'  # present once the Streamlit app itself is rendered
CLICK_AGAIN_AFTER = 45  # seconds on the sleep screen after a click before clicking once more


def look(page):
    """What the page shows: ("asleep", wake button), ("running", None) or ("waiting", None).

    The app can sit in an iframe, so every frame is searched. A frame that is just navigating away
    raises; it is skipped and looked at again on the next poll.
    """
    running = False
    for frame in page.frames:
        try:
            button = frame.get_by_role("button", name=WAKE_BUTTON)
            if button.count():
                return "asleep", button.first
            running = running or frame.locator(APP_ROOT).count() > 0
        except Exception:
            continue
    return ("running", None) if running else ("waiting", None)


def wake(page, url, timeout=240, poll=3):
    """Open url and wake the app if needed. Returns "awake", "woken", or None if it is not up in time.

    timeout counts from the start, so a slow first load uses up part of it (a load that takes all of it raises
    playwright's TimeoutError, which main() reports like any page that does not load).
    """
    start = time.monotonic()
    page.goto(url, wait_until="domcontentloaded", timeout=min(120_000, max(1, int(timeout * 1000))))
    last_click = None
    seen_running = 0
    while time.monotonic() - start < timeout:
        state, button = look(page)
        seen_running = seen_running + 1 if state == "running" else 0
        if seen_running >= 2:  # twice in a row, so a page that is about to reload does not count
            return "woken" if last_click is not None else "awake"
        if state == "asleep" and (last_click is None or time.monotonic() - last_click > CLICK_AGAIN_AFTER):
            try:
                button.click(timeout=10_000)
                last_click = time.monotonic()
            except Exception:
                pass  # the page changed under us; look again
        page.wait_for_timeout(poll * 1000)
    return None


def main(argv=None):
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("urls", nargs="+")
    parser.add_argument("--timeout", type=int, default=240, help="seconds to wait for each app (default 240)")
    parser.add_argument("--poll", type=float, default=3, help="seconds between looks at the page (default 3)")
    parser.add_argument("--screenshots", help="folder for a screenshot of every app that did not wake up")
    args = parser.parse_args(argv)

    failed = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROME_PATH") or None,
                                    args=["--no-sandbox"])
        for n, url in enumerate(args.urls, 1):
            page = browser.new_page()
            started = time.monotonic()
            try:
                result = wake(page, url, args.timeout, args.poll)
            except Exception as error:  # a page that does not load at all
                result, reason = None, f"{type(error).__name__}: {error}".splitlines()[0]
            else:
                reason = f"not up after {args.timeout}s"
            seconds = round(time.monotonic() - started)
            if result:
                print(f"OK    {url}  {result} ({seconds}s)")
            else:
                failed += 1
                print(f"FAIL  {url}  {reason}")
                if args.screenshots:
                    os.makedirs(args.screenshots, exist_ok=True)
                    page.screenshot(path=os.path.join(args.screenshots, f"app-{n}.png"))
            page.close()
        browser.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
