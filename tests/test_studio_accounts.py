"""Exercise account and session boundaries through the actual HTTP server."""

import json
from http.cookiejar import CookieJar
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import HTTPCookieProcessor, Request, build_opener

import pytest

from src.studio.server import handler
from tests.test_studio_repository import fixture


def account(base, action, password="only a temporary test"):
    return Request(
        base + "/auth/" + action,
        json.dumps({"username": "coach", "password": password}).encode(),
        {"Content-Type": "application/json", "Origin": base},
    )


def signed_in_browser(base):
    browser = build_opener(HTTPCookieProcessor(CookieJar()))
    with browser.open(account(base, "signup")) as response:
        assert "HttpOnly" in response.headers["Set-Cookie"]
    return browser


def test_local_session(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(fixture(tmp_path)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        guest = build_opener()
        with guest.open(base + "/moments.png") as image:
            assert image.headers.get_content_type() == "image/png"
            assert image.read(8) == bytes.fromhex("89504e470d0a1a0a")
        assert b'id="replay"' in guest.open(base + "/").read()
        assert guest.open(base + "/v2/").url == base + "/login"
        for path in ("/api/matches", "/media/demo", "/export/demo/summary.json"):
            with pytest.raises(HTTPError) as error:
                guest.open(base + path)
            assert error.value.code == 401
        browser = signed_in_browser(base)
        assert browser.open(base + "/v1/").status == 200
        html = browser.open(base + "/v2/").read()
        assert b"Mark paint" not in html and b"Paint filter" not in html
        assert browser.open(account(base, "logout")).status == 200
        assert browser.open(base + "/v2/").url == base + "/login"
        for request in (account(base, "signup"), account(base, "login", "wrong password")):
            with pytest.raises(HTTPError) as error:
                browser.open(request)
            assert error.value.code == 401
        browser.open(account(base, "login"))
        assert browser.open(base + "/api/matches").status == 200
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
