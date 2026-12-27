"""Tactical routes share Studio authentication, registered media and library."""

import json
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse
from urllib.request import build_opener

import pytest

from src.studio.server import handler
from tests.test_studio_accounts import signed_in_browser
from tests.test_tactical import repository


def test_integrated_tactical_routes_and_session(tmp_path):
    tactical = repository(tmp_path)
    library = tactical.library
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(library))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        guest = build_opener()
        destination = guest.open(base + "/tactical/?match=demo&frame=1").url
        assert parse_qs(urlparse(destination).query)["next"] == [
            "/tactical/?match=demo&frame=1"
        ]
        with pytest.raises(HTTPError) as error:
            guest.open(base + "/tactical/api/matches")
        assert error.value.code == 401
        browser = signed_in_browser(base)
        assert browser.open(base + "/tactical").url.endswith("/tactical/")
        html = browser.open(base + "/tactical/").read()
        assert b"./app.js" in html and b'id="openStudio"' in html
        assert browser.open(base + "/tactical/app.js").status == 200
        assert browser.open(base + "/app/workspace.js").status == 200
        assert browser.open(base + "/app/workspace.css").status == 200
        assert b'data-surface="analyze"' in html
        with browser.open(base + "/tactical/api/frame?match=demo&frame=1") as response:
            assert json.load(response)["source"]["frame"] == 1
        with browser.open(
            base + "/tactical/export.json?match=demo&start=0&end=1"
        ) as response:
            assert json.load(response)["frame_count"] == 2
        library.matches["new_saved_match"] = library.matches["demo"]
        with browser.open(base + "/tactical/api/matches") as response:
            assert any(
                m["analysis_id"] == "new_saved_match" for m in json.load(response)
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
