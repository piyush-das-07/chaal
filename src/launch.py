"""Open the unified local application using the existing Python environment."""

import argparse
import json
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def ready(base):
    try:
        with urlopen(base + "/auth/session", timeout=1) as response:
            return type(json.load(response).get("active")) is bool
    except (URLError, ValueError, OSError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a local port between 1024 and 65535")
    root = Path(__file__).resolve().parents[1]
    base = f"http://127.0.0.1:{args.port}"
    if not ready(base):
        logs = root / "exports/launch"
        logs.mkdir(parents=True, exist_ok=True)
        with (logs / (str(time.time_ns()) + ".log")).open("xb") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "src.studio.server", "--port", str(args.port)],
                cwd=root,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        for _ in range(60):
            if ready(base):
                break
            if process.poll() is not None:
                raise SystemExit(
                    "CHAAL could not start. Check exports/launch; another app may be using the port."
                )
            time.sleep(0.1)
        else:
            raise SystemExit(
                "CHAAL is still starting. Check exports/launch before trying again."
            )
    if not args.no_browser:
        webbrowser.open(base + "/app/")
    print("CHAAL " + base + "/app/", flush=True)


if __name__ == "__main__":
    main()
