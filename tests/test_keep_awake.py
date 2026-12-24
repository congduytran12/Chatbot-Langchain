"""tools/keep_awake.py against a local imitation of Community Cloud's sleep, boot and running pages.

Needs Playwright and a browser, so it is skipped where they are missing. To run it:
    pip install playwright && playwright install chromium     (or set CHROME_PATH to a Chrome/Chromium)
"""
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from tools import keep_awake  # noqa: E402

BOOT_SECONDS = 1.5
SLOW_SECONDS = 4  # how long /slow takes to answer

SLEEPING = """<html><body><p>This app has gone to sleep due to inactivity. Would you like to wake it back up?</p>
<button onclick="fetch('/wake', {method: 'POST'}).then(() => location.href = '/app')">Yes, get this app back up!</button>
</body></html>"""
BOOTING = '<html><body><p>Your app is in the oven</p><script>setTimeout(() => location.reload(), 300)</script></body></html>'
RUNNING = '<html><body><div data-testid="stApp">the app</div></body></html>'
FRAME = '<html><body><iframe title="streamlitApp" src="/app" width="600" height="300"></iframe></body></html>'


class Imitation(BaseHTTPRequestHandler):
    """/app sleeps until POST /wake, then boots for BOOT_SECONDS, then runs. /awake runs, /stuck never leaves boot."""

    woken_at = None
    wakes = 0

    def do_GET(self):
        cls = type(self)
        if self.path == "/awake":
            page = RUNNING
        elif self.path == "/stuck":
            page = BOOTING
        elif self.path == "/framed":
            page = FRAME
        elif self.path == "/slow":
            time.sleep(SLOW_SECONDS)
            page = RUNNING
        elif cls.woken_at is None:
            page = SLEEPING
        else:
            page = RUNNING if time.monotonic() - cls.woken_at > BOOT_SECONDS else BOOTING
        body = page.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):  # the browser gave up on a slow page
            pass

    def do_POST(self):
        cls = type(self)
        cls.woken_at, cls.wakes = time.monotonic(), cls.wakes + 1
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def site():
    handler = type("Handler", (Imitation,), {"woken_at": None, "wakes": 0})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield handler, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def launch(playwright):
    return playwright.chromium.launch(executable_path=os.environ.get("CHROME_PATH") or None, args=["--no-sandbox"])


@pytest.fixture(autouse=True, scope="module")
def browser_available():
    with sync_api.sync_playwright() as p:
        try:
            launch(p).close()
        except Exception as error:
            pytest.skip(f"no browser to drive: {str(error).splitlines()[0]}")


@pytest.fixture
def page():
    with sync_api.sync_playwright() as p:
        browser = launch(p)
        yield browser.new_page()
        browser.close()


def test_an_app_that_is_awake_is_left_alone(page, site):
    handler, url = site
    assert keep_awake.wake(page, url + "/awake", timeout=20, poll=0.2) == "awake"
    assert handler.wakes == 0


def test_a_sleeping_app_is_woken_and_waited_for(page, site):
    handler, url = site
    started = time.monotonic()
    assert keep_awake.wake(page, url + "/app", timeout=30, poll=0.2) == "woken"
    assert handler.wakes == 1
    assert time.monotonic() - started >= BOOT_SECONDS  # it did not stop at the boot screen


def test_the_sleep_screen_inside_an_iframe_is_found(page, site):
    handler, url = site
    assert keep_awake.wake(page, url + "/framed", timeout=30, poll=0.2) == "woken"
    assert handler.wakes == 1


def test_an_app_that_never_finishes_booting_gives_up(page, site):
    _, url = site
    assert keep_awake.wake(page, url + "/stuck", timeout=3, poll=0.2) is None


def test_a_slow_first_load_counts_against_the_time_limit(page, site):
    _, url = site
    started = time.monotonic()
    with pytest.raises(sync_api.Error):  # playwright's TimeoutError: the page needs longer than the whole limit
        keep_awake.wake(page, url + "/slow", timeout=1.5, poll=0.2)
    assert time.monotonic() - started < SLOW_SECONDS  # it did not wait for the page to answer


def test_command_line_reports_each_app_and_fails_if_one_is_down(site, capsys, tmp_path):
    _, url = site
    argv = [url + "/awake", url + "/stuck", "--timeout", "3", "--poll", "0.2", "--screenshots", str(tmp_path)]
    assert keep_awake.main(argv) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("OK") and "awake" in out[0]
    assert out[1].startswith("FAIL") and "/stuck" in out[1]
    assert (tmp_path / "app-2.png").exists() and not (tmp_path / "app-1.png").exists()


def test_command_line_succeeds_when_every_app_is_up(site, capsys):
    _, url = site
    assert keep_awake.main([url + "/awake", url + "/app", "--timeout", "30", "--poll", "0.2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == ["OK", "OK"]


def test_an_address_that_does_not_load_is_reported_not_raised(capsys):
    assert keep_awake.main(["http://127.0.0.1:9/", "--timeout", "3", "--poll", "0.2"]) == 1
    assert capsys.readouterr().out.startswith("FAIL")
