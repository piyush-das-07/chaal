"""Loopback-only Tactical Analytics workspace. No inference or upload operations."""

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from src.tactical.exports import csv_text, tables
from src.tactical.render import geometry_paths
from src.tactical.repository import TacticalRepository

STATIC = Path(__file__).parent / "web"


def handler(repo):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, mime="application/json", headers=None):
            self.send_response(code)
            for key, value in {
                "Content-Type": mime,
                "Content-Length": str(len(body)),
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                **(headers or {}),
            }.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            expected = {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }
            host = self.headers.get("Host")
            if (
                host not in expected
                or self.headers.get("Origin", "http://" + host) != "http://" + host
            ):
                return self.send(403, b'{"error":"Local origin required"}')
            path = urlparse(self.path)
            query = parse_qs(path.query, keep_blank_values=True)
            try:
                if path.path in ("/", "/index.html", "/app.js", "/style.css"):
                    name = "index.html" if path.path == "/" else path.path[1:]
                    mime = {
                        "html": "text/html",
                        "js": "text/javascript",
                        "css": "text/css",
                    }[name.split(".")[-1]]
                    return self.send(
                        200, (STATIC / name).read_bytes(), mime + "; charset=utf-8"
                    )
                if path.path == "/api/matches":
                    return self.send(200, json.dumps(repo.listing()).encode())
                if path.path == "/api/cache":
                    return self.send(200, json.dumps(repo.cache_info()).encode())
                key = query.get("match", [""])[0]
                match = repo.library.matches[key]
                if path.path == "/media":
                    return self.media(match["video"])
                direction = int(query.get("direction", ["0"])[0])
                if direction not in (-1, 0, 1):
                    raise ValueError("Invalid attack direction")
                directions = {"TEAM_1": direction, "TEAM_2": -direction}
                if path.path == "/api/frame":
                    bundle = repo.analyze(
                        key,
                        int(query.get("frame", ["0"])[0]),
                        directions,
                        spatial=query.get("spatial", ["1"])[0] == "1",
                    )
                    requested_layers = set(
                        query.get(
                            "layers",
                            ["hulls,centroids,dimensions,lines,neighbours,zones"],
                        )[0].split(",")
                    )
                    bundle["paths"] = {
                        layer: geometry_paths(bundle, {layer})
                        for layer in (
                            "hulls",
                            "centroids",
                            "dimensions",
                            "lines",
                            "neighbours",
                            "zones",
                            "manual",
                        )
                        if layer in requested_layers
                    }
                    return self.send(200, json.dumps(bundle, allow_nan=False).encode())
                if path.path in ("/api/interval", "/export.json", "/export.csv"):
                    result = repo.interval(
                        key,
                        int(query.get("start", ["0"])[0]),
                        int(query.get("end", ["0"])[0]),
                        directions=directions,
                        selected_team=query.get("team", [""])[0],
                        selected_ids=tuple(
                            int(v)
                            for v in query.get("players", [""])[0].split(",")
                            if v
                        ),
                        sigma=float(query.get("sigma", ["1.4"])[0]),
                    )
                    if path.path == "/export.csv":
                        table = query.get("table", ["player_frames"])[0]
                        return self.send(
                            200,
                            csv_text(tables(result)[table]).encode(),
                            "text/csv",
                            {
                                "Content-Disposition": 'attachment; filename="tactical.csv"'
                            },
                        )
                    headers = (
                        {"Content-Disposition": 'attachment; filename="tactical.json"'}
                        if path.path == "/export.json"
                        else None
                    )
                    return self.send(
                        200,
                        json.dumps(result, allow_nan=False).encode(),
                        headers=headers,
                    )
                return self.send(404, b'{"error":"Unavailable route"}')
            except (KeyError, ValueError, FileNotFoundError) as exc:
                return self.send(400, json.dumps({"error": str(exc)}).encode())
            except (ConnectionError, BrokenPipeError):
                pass

        def media(self, file):
            size = file.stat().st_size
            begin, end = 0, size - 1
            value = self.headers.get("Range")
            if value:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", value)
                if not match or not any(match.groups()):
                    return self.send(416, b"")
                if match[1]:
                    begin = int(match[1])
                    end = min(end, int(match[2])) if match[2] else end
                else:
                    begin = max(0, size - int(match[2]))
                if begin > end or begin >= size:
                    return self.send(
                        416, b"", headers={"Content-Range": f"bytes */{size}"}
                    )
            self.send_response(206 if value else 200)
            self.send_header(
                "Content-Type", "video/webm" if file.suffix == ".webm" else "video/mp4"
            )
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - begin + 1))
            if value:
                self.send_header("Content-Range", f"bytes {begin}-{end}/{size}")
            self.end_headers()
            with file.open("rb") as stream:
                stream.seek(begin)
                remaining = end - begin + 1
                while remaining:
                    chunk = stream.read(min(256 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port), handler(TacticalRepository(args.root))
    )
    print(f"CHAAL Tactical Analytics http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
