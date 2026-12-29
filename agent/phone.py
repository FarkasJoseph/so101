"""The arm's page for a phone on the same wifi. It passes things on to live.py's page on this computer, which stays closed to the network.
Start and stop it whenever you like, also while the arm is working.

    uv run agent/phone.py           then open the link that it prints, or point the phone's camera at the picture that it names

Only who has the link gets in: the key in it is kept in calibration/phone.key. Delete that file for a new one.
"""
import argparse
import asyncio
import contextlib
import hmac
import json
import mimetypes
import os
import re
import secrets
import subprocess
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # or numpy sets 700 MB aside
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.requests import HTTPConnection  # noqa: E402
from starlette.responses import FileResponse, PlainTextResponse, Response  # noqa: E402
from starlette.routing import Mount, Route, WebSocketRoute  # noqa: E402
from starlette.staticfiles import StaticFiles  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402
from websockets.asyncio.client import connect  # noqa: E402
from websockets.exceptions import WebSocketException  # noqa: E402

HERE = Path(__file__).parent
KEPT = HERE.parent / "calibration"  # git ignores it
FPS, WIDE = 8, 960  # the most that the phone gets of each camera


def narrow(jpeg):
    """A webcam's picture, made smaller for the wifi."""
    im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if im is None or im.shape[1] <= WIDE:
        return jpeg
    small = cv2.resize(im, (WIDE, im.shape[0] * WIDE // im.shape[1]), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()


def slim(m):
    """Of live.py's message only what the phone shows. All of it, 30 times a second, is too much for wifi."""
    if "talk" in m:
        return dict(talk=[{k: e.get(k) for k in ("id", "kind", "at", "text", "answer", "by", "began", "ended")}
                          | dict(parts=[{k: p[k] for k in ("layer", "text", "thinks", "code", "says", "began", "ended", "over")}
                                        | dict(came=p["came"] and dict(text=p["came"][1][-900:], wrong=p["came"][3])) for p in e["parts"]]) for e in m["talk"]])
    if b := m.get("brain"):
        return dict(brain={k: b[k] for k in ("works", "done", "over", "sees", "began", "ended")} | dict(
            practice=b.get("practice", ""), next=[does for does, _ in b["next"] if does][:1], moves=[m for m in b["moves"] if m["does"] or not m["ended"]][-20:]))
    if "status" in m:
        s = m["state"] or {}
        return dict(status=m["status"], now=round(m["now"]), busy=m["busy"], awake=m["awake"], asks=m["asks"], names=s.get("names"), real=s.get("real"), button=s.get("button"),
                    doing=s["steps"][-1][1] if s.get("busy") else None)


async def relay(phone, url):
    """One phone and the arm's page, for as long as the phone is there."""
    arm, newest, waits, lent, own = None, {}, {}, False, {}

    async def from_phone():
        while True:
            what = await phone.receive_json()
            if isinstance(what, dict) and "got" in what:  # it has that picture, and can have the next
                waits.pop(what["got"], None)
            elif arm:
                with contextlib.suppress(WebSocketException):  # it has just gone
                    await arm.send(json.dumps(what))

    async def from_arm():
        nonlocal arm, lent
        while True:
            try:
                async with connect(url.replace("http", "ws") + "/feed", origin=url, max_size=None, open_timeout=3, close_timeout=1) as arm:
                    await phone.send_json(dict(arm=True))
                    told, state, at, thought = {}, None, 0, None
                    async for data in arm:
                        if data[0] == 9:  # where all is in a dream, as it goes along: that is too much for wifi. The phone gets the file once it is over
                            continue
                        if isinstance(data, bytes):
                            i = data[0]  # 0, 1: the webcams, high and low. 2, 3: the robot's own, from the desk and its wrist, and these go first
                            place = i - 2 if i > 1 else 1 if i == 0 and lent else i
                            if i > 1:
                                own[place] = time.monotonic()
                            if i > 1 or time.monotonic() - own.get(place, -9) > 2:
                                newest[place] = data[1:]  # one that hasn't gone yet is dropped
                            continue
                        m = json.loads(data)
                        if "webcams" in m:
                            lent = m["webcams"][1]["lent"]
                        elif "talk" in m:
                            new = [e for e in slim(m)["talk"] if told.get(e["id"]) != e]
                            told |= {e["id"]: e for e in new}
                            if new:
                                await phone.send_json(dict(talk=new))
                        elif "dream" in m:
                            await phone.send_json(m)
                        elif "stream" in m:
                            pass
                        elif "brain" in m:
                            if (now := slim(m) or m) != thought:  # not each thought, only what is new to read
                                thought = now
                                await phone.send_json(now)
                        elif (now := slim(m)) != state or time.monotonic() - at > 1:  # once a second even if it is the same: the phone goes by that
                            state, at = now, time.monotonic()
                            await phone.send_json(now)
            except (OSError, WebSocketException):
                pass
            arm = None
            await phone.send_json(dict(arm=False))
            await asyncio.sleep(1)

    async def pictures():
        while True:
            for place in list(newest):
                if time.monotonic() - waits.get(place, 0) > 2:  # one at a time on its way, so that slow wifi never has a queue of old ones
                    waits[place] = time.monotonic()
                    await phone.send_bytes(bytes([place]) + await asyncio.to_thread(narrow, newest.pop(place)))
            await asyncio.sleep(1 / FPS)

    try:
        async with asyncio.TaskGroup() as all_three:
            for each in (from_phone, from_arm, pictures):
                all_three.create_task(each())
    except* (WebSocketDisconnect, RuntimeError):  # the phone has gone
        pass


def site(key, url):
    async def page(request):
        response = FileResponse(HERE / "phone.html", headers={"Cache-Control": "no-cache", "Referrer-Policy": "no-referrer"})
        response.set_cookie("arm", key, max_age=365 * 86400, httponly=True, samesite="strict")
        return response

    async def feed(ws):
        await ws.accept()
        await relay(ws, url)

    async def dream(request):
        """What went on in a copy of the desk, as live.py has it."""
        name = request.path_params["name"]
        if re.fullmatch(r"[0-9]+\.dream", name):
            with contextlib.suppress(OSError):
                got = await asyncio.to_thread(lambda: urllib.request.urlopen(f"{url}/dreams/{name}", timeout=3).read())
                return Response(got, media_type="application/octet-stream", headers={"Cache-Control": "max-age=3600"})
        return PlainTextResponse("no such dream", 404)

    async def stop(request):
        """Stop once more, on a connection of its own: it works even if the phone's other one has just died."""
        try:
            async with connect(url.replace("http", "ws") + "/feed", origin=url, open_timeout=3, close_timeout=.2) as arm:
                await arm.send(json.dumps("stop"))
        except (OSError, WebSocketException):
            return PlainTextResponse("the arm's page isn't running", 503)
        return PlainTextResponse("sent")

    mimetypes.add_type("text/javascript", ".js")  # Windows may have another idea
    pages = Starlette(routes=[Route("/", page), WebSocketRoute("/feed", feed), Route("/stop", stop, methods=["POST"]), Route("/dreams/{name}", dream),
                              Mount("/page", StaticFiles(directory=HERE / "page")), Mount("/model", StaticFiles(directory=HERE.parent / "model"))])

    async def app(scope, receive, send):
        if scope["type"] == "lifespan":
            return await pages(scope, receive, send)
        h = HTTPConnection(scope)
        given = h.query_params.get("key") or h.cookies.get("arm") or ""
        ours = hmac.compare_digest(given.encode(), key.encode())
        if scope["type"] == "websocket" or scope["method"] == "POST":  # and it has to be our own page that asks
            ours = ours and urlsplit(h.headers.get("origin", "")).netloc == h.headers.get("host")
        if ours:
            await pages(scope, receive, send)
        elif scope["type"] == "http":
            await PlainTextResponse("Open the link that phone.py printed.", 403)(scope, receive, send)
        else:
            await send({"type": "websocket.close", "code": 1008})
    return app


def wifi():
    """This computer's address on the wifi. The way to the internet may go another way."""
    ask = "(Get-NetIPAddress -InterfaceAlias 'Wi-Fi*' -AddressFamily IPv4 -AddressState Preferred).IPAddress"
    found = subprocess.run(["powershell", "-NoProfile", "-Command", ask], capture_output=True, text=True).stdout.split()
    if not found:
        raise SystemExit("This computer has no wifi address. Give one with --host.")
    return found[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", help="the address to listen on (default: this computer's on the wifi)")
    ap.add_argument("--port", type=int, default=8021)
    ap.add_argument("--arm", type=int, default=8020, help="the port of live.py's page on this computer")
    args = ap.parse_args()
    host, file = args.host or wifi(), KEPT / "phone.key"
    KEPT.mkdir(exist_ok=True)
    if not file.exists():
        file.write_text(secrets.token_urlsafe(16))
    key = file.read_text().strip()
    link = f"http://{host}:{args.port}/?key={key}"
    code = cv2.copyMakeBorder(cv2.QRCodeEncoder.create().encode(link), 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(str(KEPT / "phone.png"), cv2.resize(code, None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST))
    print(f"On the phone, on the same wifi: {link}\nThe same as a picture for its camera: {KEPT / 'phone.png'}\nCtrl+C ends this. The arm goes on.", flush=True)
    cv2.setNumThreads(1)  # the other cores are for the arm
    uvicorn.run(site(key, f"http://127.0.0.1:{args.arm}"), host=host, port=args.port, log_level="warning", access_log=False,
                ws_per_message_deflate=False, timeout_graceful_shutdown=1)


if __name__ == "__main__":
    main()
