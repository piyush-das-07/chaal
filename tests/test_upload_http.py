import json
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from src.studio.server import handler
from tests.test_analysis_upload import video_bytes
from tests.test_studio_accounts import signed_in_browser
from tests.test_studio_repository import fixture


def test_real_upload_and_foreign_origin_rejection(tmp_path):
    repo = fixture(tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(repo))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        urlopen = signed_in_browser(base).open
        body = video_bytes(tmp_path)
        req = Request(
            base + "/api/uploads?sport=football",
            data=body,
            headers={
                "Content-Type": "application/octet-stream",
                "X-File-Name": "sample.avi",
                "Origin": base,
            },
        )
        with urlopen(req) as response:
            result = json.load(response)
            assert response.status == 201 and result["preflight"]["can_attempt"]
        with pytest.raises(HTTPError) as exc:
            urlopen(
                Request(
                    base + "/api/uploads",
                    data=body,
                    headers={"Origin": "https://example.org"},
                )
            )
        assert exc.value.code == 403
        with pytest.raises(HTTPError) as exc:
            urlopen(Request(base + "/api/matches", headers={"Host": "example.org"}))
        assert exc.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
