"""Browser-owned setup and lifecycle routes for the opt-in community worker."""
from __future__ import annotations

import fcntl
import ipaddress
import re
import secrets
import threading
from urllib.parse import urlparse

from fastapi import Request
from fastapi.responses import JSONResponse
from community_worker import CommunityWorker

COOKIE = "tater_community_setup"


def acquire_file_slot(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def release_file_slot(handle):
    if handle is not None:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def install_community_routes(app, source, data, *, acquire_slot, release_slot, readiness, local_only=False):
    manager = None
    lock = threading.Lock()

    def get_worker():
        nonlocal manager
        with lock:
            if manager is None:
                manager = CommunityWorker(source, data, acquire_slot=acquire_slot,
                                          release_slot=release_slot, readiness=readiness)
            return manager

    def local_access(request):
        if not local_only:
            return True
        try:
            return (request.url.hostname in {"localhost", "127.0.0.1", "::1"}
                    and request.client is not None and ipaddress.ip_address(request.client.host).is_loopback)
        except ValueError:
            return False

    def cookie(request):
        value = request.cookies.get(COOKIE, "")
        return value if re.fullmatch(r"[a-f0-9]{64}", value) else ""

    @app.get("/api/community/status")
    def status(request: Request, storage: bool = False):
        if not local_access(request):
            return JSONResponse({"error": "Open community training on the Mac running the trainer."}, status_code=403)
        response = JSONResponse(get_worker().status(cookie(request), scan_storage=storage))
        response.headers["Cache-Control"] = "no-store"
        if not cookie(request):
            response.set_cookie(COOKIE, secrets.token_hex(32), max_age=86400, httponly=True,
                                samesite="strict", secure=request.url.scheme == "https", path="/api/community")
        return response

    @app.post("/api/community/{action}")
    def action(action: str, request: Request, payload: dict = None):
        origin = urlparse(request.headers.get("origin", ""))
        if (not local_access(request) or not cookie(request) or origin.scheme not in {"http", "https"}
                or origin.netloc != request.url.netloc or origin.username or origin.password
                or request.headers.get("sec-fetch-site", "same-origin") == "cross-site"):
            return JSONResponse({"error": "Open community training from the trainer page, then try again."}, status_code=403)
        worker, values = get_worker(), payload or {}
        if worker.shutdown_event.is_set():
            return JSONResponse({"error": "The trainer is shutting down."}, status_code=409)
        try:
            result = {}
            if action in {"connect", "check"}:
                worker.connect(cookie(request), check_only=action == "check")
            elif action == "cancel_auth":
                worker.cancel_auth(cookie(request))
            elif action == "settings":
                worker.configure(values)
            elif action == "enable":
                worker.enable()
            elif action in {"pause", "stop"}:
                worker.pause(stop_now=action == "stop")
            elif action == "disconnect":
                worker.disconnect()
            elif action == "cleanup":
                if values.get("include_unfinished", False) not in (True, False):
                    raise ValueError("Choose whether to discard unfinished jobs.")
                result = worker.cleanup(include_unfinished=values.get("include_unfinished") is True)
            else:
                raise ValueError("Unknown community action.")
            return {**worker.status(cookie(request)), "result": result}
        except ValueError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        except (RuntimeError, OSError) as error:
            return JSONResponse({"error": str(error)}, status_code=409)

    @app.on_event("startup")
    def startup():
        get_worker().start()

    @app.on_event("shutdown")
    def shutdown():
        if manager is not None:
            manager.shutdown()

    return get_worker
