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

            async def shot(name):
                result = await call("Page.captureScreenshot", {"format": "png"})
                (output / (name + ".png")).write_bytes(base64.b64decode(result["data"]))

            await until("document.querySelector('[data-login]')!==null")
            await js(
                "fetch('/auth/signup',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({username:'flow-test',password:'temporary-flow-pass'})})"
            )
            await js(
                "fetch('/auth/logout',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'})"
            )
            await js("document.querySelector('[data-login]').click()")
            await until(
                "location.pathname==='/login' && document.querySelector('dialog')?.open"
            )
            await js(
                "document.querySelector('[name=username]').value='flow-test';document.querySelector('[name=password]').value='temporary-flow-pass';document.querySelector('form').requestSubmit()"
            )
            await until(
                "window.chaal?.section==='projects' && document.querySelector('[data-open]')!==null"
            )
            assert await js(
                "document.querySelector('aside').getBoundingClientRect().width===0"
            )
            assert await js("document.querySelector('.chaal-modes').hidden")
            assert await js("getComputedStyle(document.querySelector('.application>header')).display==='none'")
            assert await js("getComputedStyle(document.querySelector('#theme')).display==='none'")
            await shot("matches")
            await js("document.querySelector('[data-open=project3]').click()")
            await until("window.studioV2?.current?.frame===0")
            await until("document.querySelector('#video').readyState>=2 && !document.querySelector('#video').seeking && !document.querySelector('#refreshDensity').disabled")
            await js("studioV2.seek(43)")
            await until("studioV2.current?.frame===43")
            assert await js(
                "getComputedStyle(document.querySelector('#sidebar')).display==='none'"
            )
            assert await js(
                "document.querySelector('[data-mode=review]').getAttribute('aria-current')==='page'"
            )
            await shot("review")
            await js("document.querySelector('[data-mode=analyze]').click()")
            await until("window.tactical?.bundle?.source.frame===43")
            assert await js(
                "tactical.bundle.source.provenance.analysis_id==='project3'"
            )
            assert await js(
                "document.querySelector('[data-mode=analyze]').getAttribute('aria-current')==='page'"
            )
            assert await js("!tactical.bundle.source.calibration.projection_available")
            await shot("analyze")
            await js("document.querySelector('#next').click()")
            await until("tactical.bundle?.source.frame===44")
            await js("document.querySelector('[data-mode=players]').click()")
            await until("window.chaal?.section==='players'")
            assert await js("new URLSearchParams(location.search).get('frame')==='44'")
            await js(
                "document.querySelector('#rangeStart').value=43;document.querySelector('#rangeEnd').value=44;document.querySelector('#calculate').click()"
            )
            await until("document.querySelector('#paths')!==null")
            assert await js("getComputedStyle(document.querySelector('.chaal-modes')).flexDirection==='row'")
            assert await js("document.querySelector('.chaal-modes').getBoundingClientRect().height<65")
            await shot("players")
            await js("document.querySelector('[data-mode=corrections]').click()")
            await until("document.querySelector('#reviewTrack')!==null")
            assert await js("document.querySelector('#reviewFrame').value==='44'")
            await js("document.querySelector('[data-mode=review]').click()")
            await until("window.studioV2?.current?.frame===44")
            await js("document.querySelector('[data-review-page=clips]').click()")
            await until("studioV2.state.page==='clips'")
            await js("document.querySelector('[data-mode=review]').click()")
            await until("studioV2.state.page==='studio'")
            await call(
                "Emulation.setDeviceMetricsOverride",
                {"width": 1366, "height": 768, "deviceScaleFactor": 1, "mobile": False},
            )
            assert await js("document.documentElement.scrollWidth<=innerWidth")
            await shot("review-laptop")
            await js("document.querySelector('[data-mode=analyze]').click()")
            await until("window.tactical?.bundle?.source.frame===44")
            await shot("analyze-laptop")
            await js("document.querySelector('.chaal-library').click()")
            await until("window.chaal?.section==='projects'")
            await call(
                "Emulation.setDeviceMetricsOverride",
                {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True},
            )
            assert await js("document.documentElement.scrollWidth<=innerWidth")
            await shot("matches-mobile")
            await call("Emulation.clearDeviceMetricsOverride")
            await js("document.querySelector('[data-open=project2]').click()")
            await until("window.studioV2?.current?.frame===0")
            await js("document.querySelector('#match').value='psg_inter';document.querySelector('#match').dispatchEvent(new Event('change'))")
            await until("studioV2.current?.frame===0 && studioV2.state.match==='psg_inter' && document.querySelector('.chaal-match-name').textContent==='psg_inter'")
            await js("document.querySelector('[data-mode=analyze]').click()")
            await until("window.tactical?.bundle?.source.provenance.analysis_id==='psg_inter'")
            assert not errors, errors
            print(
                "Homepage login -> matches -> Review / Analyze -> player/correction modes and round-trip frame checks passed",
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
