"""Isolated headless Chrome acceptance test for the local V2 dashboard.

Uses existing websockets and installed Chrome; never drives the user's browser.
Start src.studio.server first. Evidence goes into a fresh, ignored export folder.
"""

import asyncio
import base64
import json
import subprocess
from pathlib import Path
from urllib.request import urlopen

import websockets


async def verify(url, output):
    output.mkdir(parents=True, exist_ok=False)
    profile = output / "chrome_profile"
    log = (output / "chrome.log").open("wb")
    process = await asyncio.to_thread(
        subprocess.Popen,
        [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "--headless",
            "--disable-gpu",
            "--no-first-run",
            "--window-size=1600,1100",
            "--enable-logging=stderr",
            "--autoplay-policy=no-user-gesture-required",
            "--remote-debugging-port=0",
            f"--user-data-dir={profile.resolve()}",
            url,
        ],
        stdout=log,
        stderr=log,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    errors = []
    try:
        for _ in range(100):
            if (profile / "DevToolsActivePort").exists():
                break
            await asyncio.sleep(0.1)
        port = int((profile / "DevToolsActivePort").read_text().splitlines()[0])

        def targets():
            with urlopen(f"http://127.0.0.1:{port}/json") as response:
                return json.load(response)

        tabs = await asyncio.to_thread(targets)
        endpoint = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
        print(endpoint, flush=True)
        async with websockets.connect(endpoint, max_size=20_000_000, proxy=None) as ws:
            counter = 0

            async def call(method, params=None):
                nonlocal counter
                counter += 1
                await ws.send(
                    json.dumps(
                        {"id": counter, "method": method, "params": params or {}}
                    )
                )
                while True:
                    message = json.loads(await asyncio.wait_for(ws.recv(), 45))
                    if message.get("method") == "Runtime.exceptionThrown":
                        errors.append(message["params"])
                    if message.get("id") == counter:
                        if "error" in message:
                            raise RuntimeError(message["error"])
                        return message.get("result", {})

            async def js(expression):
                result = await call(
                    "Runtime.evaluate",
                    {
                        "expression": expression,
                        "returnByValue": True,
                        "awaitPromise": True,
                    },
                )
                if "exceptionDetails" in result:
                    raise RuntimeError(result["exceptionDetails"])
                return result["result"].get("value")

            async def until(expression):
                for _ in range(100):
                    if await js(expression):
                        return
                    await asyncio.sleep(0.1)
                raise AssertionError(
                    f"Timed out: {expression}; browser errors: {errors}"
                )

            await call("Runtime.enable")
            await call("Page.enable")

            await until("document.querySelector('header')!==null")
            await js(
                "fetch('/auth/signup',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({username:'video-fit',password:'temporary-video-fit-pass'})})"
            )
            await js("location.href='/v2/?match=broadcast&frame=30'")
            await until(
                "window.studioV2?.current?.frame===30 && document.querySelector('#video').readyState>=2"
            )
            measures = []
            for width, height in [(1917, 918), (1366, 768)]:
                await call(
                    "Emulation.setDeviceMetricsOverride",
                    {
                        "width": width,
                        "height": height,
                        "deviceScaleFactor": 1,
                        "mobile": False,
                    },
                )
                await js(
                    "new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"
                )
                geometry = await js(
                    "(()=>{const v=document.querySelector('#video'),s=document.querySelector('#videoSurface').getBoundingClientRect(),o=document.querySelector('#overlay').getBoundingClientRect();return {width:s.width,height:s.height,sourceAspect:v.videoWidth/v.videoHeight,overlayWidth:o.width,overlayHeight:o.height,offsetX:o.left-s.left,offsetY:o.top-s.top,frame:document.querySelector('#overlay').dataset.frame,viewport:innerWidth,documentWidth:document.documentElement.scrollWidth}})()"
                )
                assert (
                    abs(
                        geometry["width"] / geometry["height"]
                        - geometry["sourceAspect"]
                    )
                    < 0.01
                ), geometry
                assert (
                    abs(geometry["overlayWidth"] - geometry["width"]) < 2
                    and abs(geometry["overlayHeight"] - geometry["height"]) < 2
                ), geometry
                assert abs(geometry["offsetX"]) < 1 and abs(geometry["offsetY"]) < 1, (
                    geometry
                )
                assert geometry["documentWidth"] <= width, geometry
                assert geometry["frame"] == "30", geometry
                measures.append(geometry)
                shot = await call("Page.captureScreenshot", {"format": "png"})
                (output / f"video-fit-{width}.png").write_bytes(
                    base64.b64decode(shot["data"])
                )
            await js(
                "document.querySelector('#timelinePanel').scrollIntoView({block:'center'})"
            )
            assert await js(
                "document.querySelector('#timelinePanel').getBoundingClientRect().bottom<=innerHeight+1"
            )
            await js("studioV2.seek(31)")
            await until(
                "studioV2.current?.frame===31 && document.querySelector('#overlay').dataset.frame==='31'"
            )
            (output / "geometry.json").write_text(
                json.dumps(measures, indent=2), encoding="utf8"
            )
            assert not errors, errors
            print(
                "Native aspect ratio, edge-to-edge footage, overlay alignment, frame stepping and timeline access passed",
                output,
            )
    finally:
        process.terminate()
        process.wait(timeout=10)
        log.close()


if __name__ == "__main__":
    import argparse
    from http.server import ThreadingHTTPServer
    from tempfile import TemporaryDirectory
    from threading import Thread

    import src.studio.server as studio
    from src.studio.accounts import Accounts

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as temporary:
        account_root = Path(temporary)
        library = studio.Repository(Path.cwd())
        studio.Accounts = lambda root: Accounts(account_root)
        try:
            server = ThreadingHTTPServer(("127.0.0.1", 0), studio.handler(library))
        finally:
            studio.Accounts = Accounts
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            asyncio.run(verify(f"http://127.0.0.1:{server.server_port}/", args.output))
        finally:
            server.shutdown()
            server.server_close()
