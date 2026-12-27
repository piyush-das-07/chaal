import json
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from src.studio.server import handler
from tests.test_studio_accounts import signed_in_browser
from tests.test_studio_repository import fixture


def test_media_range_and_registered_paths(tmp_path):
    repo = fixture(tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(repo))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        urlopen = signed_in_browser(url).open
        with urlopen(Request(url + "/media/demo", headers={"Range": "bytes=1-3"})) as r:
            assert (
                r.status == 206
                and r.read() == b"edi"
                and r.headers["Content-Range"] == "bytes 1-3/5"
            )
        with pytest.raises(HTTPError) as e:
            urlopen(Request(url + "/media/demo", headers={"Range": "bytes=99-100"}))
        assert e.value.code == 416
        with pytest.raises(HTTPError):
            urlopen(url + "/media/../secret")
        with pytest.raises(HTTPError):
            urlopen(url + "/export/demo/../../secret")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_v2_entry_assets_and_summary_routes(tmp_path):
    repo = fixture(tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(repo))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        urlopen = signed_in_browser(url).open
        with urlopen(url + "/v2") as response:
            assert response.url.endswith("/v2/")
            assert b"./app.js" in response.read()
        for asset in ("app.js", "pages.js", "overlay.js", "data.js", "pitch.js", "style.css"):
            with urlopen(url + "/v2/" + asset) as response:
                assert response.status == 200
                assert response.headers["Content-Type"].startswith(
                    "text/css" if asset.endswith("css") else "text/javascript"
                )
        with urlopen(url + "/api/overview/demo") as response:
            result = json.load(response)
            assert result["totals"]["frames"] == 1
            assert result["tracks"][0]["id"] == 8
        with urlopen(url + "/api/stats/demo?start=0&end=0&players=999") as response:
            assert json.load(response)["totals"]["player_observations"] == 0
        for resource in ("/v2/../server.py", "/v2/server.py", "/api/stats/demo?start=-1"):
            with pytest.raises(HTTPError):
                urlopen(url + resource)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
