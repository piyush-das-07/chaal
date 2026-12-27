"""Local saved-analysis browser. Serves only registered media and evidence."""

import argparse
import json
import re
from collections import OrderedDict
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import RLock
from urllib.parse import parse_qs, unquote, urlencode, urlparse

from src.analysis_upload import UploadError, UploadStore
from src.studio.accounts import Accounts
from src.studio.jobs import Jobs
from src.studio.product import ManualReview, ProductStore
from src.teams.team_review import TeamReview

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).parent / "web"


class Repository:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.team_review = TeamReview(self.root)
        self.manual_review = ManualReview(self.root)
        self.products = ProductStore(self.root)
        self.manual_version = None
        self.matches = {}
        self.cache = OrderedDict()
        self.summary_cache = OrderedDict()
        self.lock = RLock()
        exports = self.root / "exports"
        sources = [
            (
                "broadcast",
                exports / "integrated_broadcast_full_v1",
                exports / "broadcast_evidence_v1/blocks",
            )
        ]
        sources += [
            (p.name, p, None)
            for p in (exports / "role_multiclip_v1").glob("*")
            if (p / "summary.json").exists()
        ]
        for key, folder, blocks in sources:
            if not (folder / "summary.json").is_file():
                continue
            summary = json.loads((folder / "summary.json").read_bytes())
            video = Path(summary["source_video"])
            if not video.is_absolute():
                video = self.root / video
            video = video.resolve()
            if not video.is_relative_to(self.root) or not video.is_file():
                continue
            self.matches[key] = {
                "folder": folder,
                "blocks": blocks,
                "video": video,
                "summary": summary,
            }

        self.jobs = Jobs(self)
        labels = exports / "role_spot_pipeline_v1/candidate_class_annotations.json"
        self.paint = set()
        if labels.is_file():
            self.paint = {
                (r["clip"], r["frame"], tuple(r["box"]))
                for r in json.loads(labels.read_bytes())["items"]
                if r.get("class") == "paint"
            }

    def listing(self):
        with self.lock:
            matches = list(self.matches.items())
        return [
            {
                "analysis_id": k,
                **({"title": v["title"]} if "title" in v else {}),
                "metadata": v["summary"]["video_metadata"],
                "schema_version": 1,
                "sport": v["summary"].get("geometry", {}).get("sport", "football"),
            }
            for k, v in matches
        ]

    def frames(self, key, page):
        with self.lock:
            return self._frames(key, page)

    def _frames(self, key, page):
        version = self.manual_review.refresh()
        if version != self.manual_version:
            self.cache.clear()
            self.summary_cache.clear()
            self.manual_version = version
        match = self.matches[key]
        observation_source = (
            match["blocks"] / f"{page:04}.json"
            if match["blocks"] else match["folder"] / "observations.json"
        )
        token = (key, page)
        if token in self.cache:
            self.cache.move_to_end(token)
            return self.cache[token]
        if match["blocks"]:
            p = match["blocks"] / f"{page:04}.json"
            if not p.exists():
                raise KeyError(page)
            raw = json.loads(p.read_bytes())
        else:
            # Smaller legacy analyses are cached as a single input, outputs remain paged.
            p = match["folder"] / "observations.json"
            raw = json.loads(p.read_bytes())["frames"][page * 300 : (page + 1) * 300]
            if not raw:
                raise KeyError(page)
        fps = match["summary"]["video_metadata"]["fps"]
        frames = []
        for f in raw:
            rows = []
            manual_events = self.manual_review.active(key, f["frame"], observation_source)
            for p in f["players"]:
                p = self.team_review.apply(key, f["frame"], p)
                p = self.manual_review.apply(key, f["frame"], p, observation_source, events=manual_events)
                box = p.get("box") or [p["bbox_" + c] for c in ("x1", "y1", "x2", "y2")]
                xy = (
                    p.get("xy")
                    if "xy" in p
                    else (
                        [p["pitch_x"], p["pitch_y"]]
                        if p.get("calibration_reliable")
                        and p.get("pitch_x") is not None
                        else None
                    )
                )
                rows.append(
                    {
                        "original_track_id": p.get("id", p.get("track_id")),
                        "team_correction": p.get("team_correction"),
                        "manual_correction": p.get("manual_correction"),
                        "automated_classification": p.get("automated_classification"),
                        "team_before_correction": p.get("team_before_correction"),
                        "team": p["team"],
                        "role": p["role"],
                        "box": box,
                        "contact": {
                            "x": p.get("foot_x", (box[0] + box[2]) / 2),
                            "y": p.get("foot_y", box[3] - 1),
                            "source": "box_foot_proxy",
                            "state": "estimated",
                        },
                        "pitch": None
                        if xy is None
                        else {"x": xy[0], "y": xy[1], "state": "estimated"},
                        "confidence": {
                            "detection": p.get("score", p.get("confidence"))
                        },
                        "quality": {
                            "overlap": p.get("overlap"),
                            "identity": "original_tracklet_unvalidated",
                        },
                    }
                )
            ball = f.get("ball")
            point = None
            if ball:
                point = ball.get("center_pixels")
                if point is None:
                    a, b, c, d = ball["xyxy"]
                    point = [(a + c) / 2, (b + d) / 2]
            frames.append(
                {
                    "frame": f["frame"],
                    "timestamp": f.get("timestamp", f["frame"] / fps),
                    "players": rows,
                    "ball": None
                    if point is None
                    else {
                        "point": point,
                        "reviewed_paint": (
                            key,
                            f["frame"],
                            tuple(ball.get("xyxy") or ()),
                        )
                        in self.paint,
                        "state": "observed",
                        "provenance": "saved detection; active identity unverified",
                    },
                    "cut": f.get("cut", f.get("shot_boundary_suspected", False)),
                    "calibration": {
                        "available": any(p["pitch"] is not None for p in rows),
                        "reason": "Saved experimental mapping; accuracy unverified",
                    },
                }
            )
        result = {
            "schema_version": 1,
            "analysis_id": key,
            "metadata": match["summary"]["video_metadata"],
            "frames": frames,
        }
        self.cache[token] = result
        while len(self.cache) > 4:
            self.cache.popitem(last=False)
        return result


def handler(repo):
    # Import at service construction so the saved-library module stays reusable.
    from src.studio.product_service import ProductService
    from src.tactical.repository import TacticalRepository
    from src.tactical.server import handler as tactical_handler

    accounts = Accounts(repo.root)
    tactical_repo = TacticalRepository(repo.root, library=repo)
    tactical = tactical_handler(tactical_repo)
    product = ProductService(repo, tactical_repo)

    class Handler(tactical):
        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            super().end_headers()

        def account(self, action):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if (
                    self.headers.get_content_type() != "application/json"
                    or self.headers.get("Transfer-Encoding")
                    or not 0 < length <= 4096
                ):
                    raise ValueError
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise TypeError
                status, error, token = accounts.authenticate(
                    action, payload, self.headers
                )
            except (ValueError, TypeError):
                return self.send(400, b'{"error":"Invalid account request"}')
            if error:
                return self.send(status, json.dumps({"error": error}).encode())
            cookie = f"chaal_{self.server.server_port}={token}; Path=/; HttpOnly; SameSite=Strict"
            if not token:
                cookie += "; Max-Age=0"
            return self.send(200, b"{}", extra={"Set-Cookie": cookie})

        def handle(self):
            # Browsers routinely cancel range requests during video seeks.
            try:
                super().handle()
            except ConnectionError:
                pass

        def local_request(self):
            port = self.server.server_port
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            return host in hosts and (origin is None or origin == f"http://{host}")

        def do_POST(self):
            if not self.local_request():
                return self.send(403, b'{"error":"Local application origin required"}')
            path = urlparse(self.path).path
            if path in ("/auth/signup", "/auth/login", "/auth/logout"):
                return self.account(path.split("/")[-1])
            if not accounts.active(self.headers):
                return self.send(401, b'{"error":"Log in to Match Studio"}')
            if path.startswith("/api/product/"):
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding") or not 0 < length <= 2 * 1024**2:
                        raise ValueError("Use a JSON request up to 2 MB")
                    return self.json(product.post(path, json.loads(self.rfile.read(length))))
                except (ValueError, TypeError, KeyError, OSError) as exc:
                    message = "A calibration sidecar already exists; preserve it and review versions before replacement." if isinstance(exc, FileExistsError) else str(exc)
                    return self.send(400, json.dumps({"error": message}).encode())
            job = re.fullmatch(r"/api/jobs/([0-9a-f]{32})", path)
            if job:
                if self.headers.get("X-Studio-Action") != "analyse":
                    return self.send(403, b'{"error":"Use Studio"}')
                try:
                    return self.json(repo.jobs.start(job[1]))
                except UploadError as exc:
                    return self.send(
                        exc.status, json.dumps({"error": str(exc)}).encode()
                    )
            if urlparse(self.path).path != "/api/uploads":
                return self.send(404, b'{"error":"Unavailable operation"}')
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if self.headers.get("Transfer-Encoding"):
                    raise UploadError("Use a declared file length", 411)
                sport = parse_qs(urlparse(self.path).query).get("sport", ["football"])[
                    0
                ]
                name = unquote(self.headers.get("X-File-Name", "video"))
                store = UploadStore(repo.root / "data/uploads")
                record = store.receive(self.rfile, length, name, sport)
                return self.send(201, json.dumps(record, allow_nan=False).encode())
            except UploadError as error:
                return self.send(
                    error.status, json.dumps({"error": str(error)}).encode()
                )
            except ValueError:
                return self.send(400, b'{"error":"Invalid request length"}')

        def log_message(self, *args):
            pass

        def send(self, code, body, mime="application/json", extra=None, headers=None):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in {**(extra or {}), **(headers or {})}.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def json(self, value):
            self.send(200, json.dumps(value, allow_nan=False).encode())

        def do_GET(self):
            if not self.local_request():
                return self.send(403, b'{"error":"Local application origin required"}')
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path in (
                    "/",
                    "/login",
                    "/signup",
                    "/home.css",
                    "/home.js",
                    "/moments.png",
                ):
                    if path == "/moments.png":
                        image = STATIC.parent / "home/moments.png"
                        return self.send(200, image.read_bytes(), "image/png")
                    name = path[1:] if "." in path else "index.html"
                    mime = {
                        "index.html": "text/html",
                        "home.css": "text/css",
                        "home.js": "text/javascript",
                    }[name]
                    return self.send(
                        200,
                        (STATIC.parent / "home" / name).read_bytes(),
                        mime + "; charset=utf-8",
                    )
                if path == "/auth/session":
                    return self.json({"active": accounts.active(self.headers)})
                if not accounts.active(self.headers):
                    if path in ("/tactical", "/tactical/", "/app", "/app/"):
                        destination = path + (
                            "?" + parsed.query if parsed.query else ""
                        )
                        return self.send(
                            302,
                            b"",
                            extra={
                                "Location": "/login?" + urlencode({"next": destination})
                            },
                        )
                    if path in ("/v2", "/v2/", "/v2/index.html", "/v1/"):
                        return self.send(302, b"", extra={"Location": "/login"})
                    return self.send(401, b'{"error":"Log in to Match Studio"}')
                if path == "/app":
                    return self.send(302, b"", extra={"Location": "/app/" + ("?" + parsed.query if parsed.query else "")})
                if path.startswith(("/app/", "/api/product/")):
                    body, mime = product.get(path, parse_qs(parsed.query, keep_blank_values=True))
                    return self.send(200, body, mime) if mime else self.json(body)
                if path == "/tactical":
                    return self.send(
                        302,
                        b"",
                        extra={
                            "Location": "/tactical/"
                            + ("?" + parsed.query if parsed.query else "")
                        },
                    )
                if path.startswith("/tactical/"):
                    original_path = self.path
                    self.path = self.path[len("/tactical") :]
                    try:
                        return tactical.do_GET(self)
                    finally:
                        self.path = original_path
                if path == "/api/matches":
                    return self.json(repo.listing())
                if path.startswith("/api/jobs/"):
                    return self.json(repo.jobs.status(path.split("/")[-1]))
                if path.startswith(("/api/overview/", "/api/stats/")):
                    from src.studio.summaries import summarize

                    key = path.split("/")[-1]
                    query = parse_qs(parsed.query)
                    start = int(query.get("start", ["0"])[0])
                    end = int(query["end"][0]) if "end" in query else None
                    ids = tuple(
                        int(v) for v in query.get("players", [""])[0].split(",") if v
                    )
                    team = query.get("team", [""])[0]
                    token = (key, start, end, ids, team)
                    with repo.lock:
                        if token not in repo.summary_cache:
                            repo.summary_cache[token] = summarize(
                                repo, key, start, end, ids, team
                            )
                        repo.summary_cache.move_to_end(token)
                        while len(repo.summary_cache) > 8:
                            repo.summary_cache.popitem(last=False)
                        response = repo.summary_cache[token]
                    return self.json(response)
                if path.startswith("/api/frames/"):
                    key = path.split("/")[-1]
                    page = int(parse_qs(parsed.query).get("page", ["0"])[0])
                    if page < 0:
                        raise ValueError("page")
                    return self.json(repo.frames(key, page))
                if path.startswith("/media/"):
                    key = path.split("/")[-1]
                    file = repo.matches[key]["video"]
                    size = file.stat().st_size
                    begin, end = 0, size - 1
                    code = 200
                    value = self.headers.get("Range")
                    if value:
                        m = re.fullmatch(r"bytes=(\d*)-(\d*)", value)
                        if not m or not any(m.groups()):
                            return self.send(416, b"")
                        if m[1]:
                            begin = int(m[1])
                            end = min(size - 1, int(m[2])) if m[2] else size - 1
                        else:
                            begin = max(0, size - int(m[2]))
                        if begin > end or begin >= size:
                            return self.send(
                                416, b"", extra={"Content-Range": f"bytes */{size}"}
                            )
                        code = 206
                    self.send_response(code)
                    self.send_header(
                        "Content-Type",
                        "video/webm" if file.suffix.lower() == ".webm" else "video/mp4",
                    )
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(end - begin + 1))
                    if code == 206:
                        self.send_header("Content-Range", f"bytes {begin}-{end}/{size}")
                    self.end_headers()
                    with file.open("rb") as f:
                        f.seek(begin)
                        remaining = end - begin + 1
                        while remaining:
                            chunk = f.read(min(262144, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                    return
                if path.startswith("/export/"):
                    _, _, key, name = path.split("/")
                    if name not in {
                        "player_positions.csv",
                        "summary.json",
                        "observations.json",
                    }:
                        raise KeyError(name)
                    file = repo.matches[key]["folder"] / name
                    return self.send(
                        200,
                        file.read_bytes(),
                        "text/csv" if name.endswith("csv") else "application/json",
                    )
                allowed = {
                    "/v1/": "index.html",
                    "/v1/app.js": "app.js",
                    "/v1/style.css": "style.css",
                    "/app.js": "app.js",
                    "/style.css": "style.css",
                }
                if path == "/v2":
                    return self.send(302, b"", extra={"Location": "/v2/"})
                if path == "/v2/":
                    file = STATIC.parent / "web_v2/index.html"
                elif path.startswith("/v2/"):
                    relative = path.removeprefix("/v2/")
                    if "/" in relative or not re.fullmatch(
                        r"[a-zA-Z0-9_-]+\.(?:js|css|html)", relative
                    ):
                        raise KeyError(path)
                    file = STATIC.parent / "web_v2" / relative
                else:
                    file = STATIC / allowed[path]
                return self.send(
                    200,
                    file.read_bytes(),
                    {
                        "html": "text/html; charset=utf-8",
                        "js": "text/javascript; charset=utf-8",
                        "css": "text/css",
                    }[file.suffix[1:]],
                )
            except (KeyError, ValueError, FileNotFoundError):
                self.send(404, b'{"error":"Unavailable resource"}')
            except ConnectionError:
                pass

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port), handler(Repository(args.project_root))
    )
    print(f"Match Studio http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
