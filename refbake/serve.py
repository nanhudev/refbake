"""Loopback-only studio. One processing slot, ephemeral session files."""

import importlib.util
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .workflow import Options, adapter_ready, new_adapter, process

STATIC = Path(__file__).with_name("studio")
FILES = {
    "refined.glb",
    "base.glb",
    "input.glb",
    "naive.glb",
    "coverage.glb",
    "report.json",
    "reference.png",
    "refined.jpg",
    "input.jpg",
}
ALLOWED_ERRORS = {
    "image_limit",
    "invalid_image",
    "invalid_glb",
    "mesh_limit",
    "missing_adapter",
    "empty_matte",
    "static_mesh_only",
    "flat_input",
    "raster_budget",
    "external_resources",
    "invalid_export",
    "atlas",
}


@dataclass
class Job:
    path: Path
    state: str = "reading"
    error: str = ""
    finished: float = 0.0


class Session:
    def __init__(self):
        self.directory = TemporaryDirectory(prefix="refbake-session-")
        self.jobs = {}
        self.current = threading.Lock()
        self.provider = None
        self.worker = None

    def purge(self):
        import shutil

        old = [k for k, j in self.jobs.items() if j.finished]
        while old:
            k = old.pop(0)
            if len(old) < 7 and time.time() - self.jobs[k].finished < 3600:
                break
            j = self.jobs.pop(k)
            shutil.rmtree(j.path, ignore_errors=True)

    def run(self, job, photo, mesh, alpha, options):
        def stage(s):
            job.state = s

        try:
            if mesh is None and not self.provider:
                stage("reading")
                self.provider = new_adapter()
            process(
                photo,
                job.path,
                glb=mesh,
                mask=alpha,
                options=options,
                provider=self.provider,
                progress=stage,
            )
            job.state = "finished"
        except Exception as exc:  # noqa: BLE001 - isolate failed jobs from the loopback service
            import logging

            logging.getLogger("refbake").error(
                "Stage %s: %s", job.state, type(exc).__name__
            )
            job.error = (
                str(exc)
                if isinstance(exc, ValueError) and str(exc) in ALLOWED_ERRORS
                else "failed"
            )
            job.state = "error"
        finally:
            job.finished = time.time()
            self.current.release()


async def _bounded(upload, limit):
    if upload is None:
        return None
    raw = await upload.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("size")
    return raw


def studio(port=7861, static=STATIC):
    @asynccontextmanager
    async def lifespan(app):
        runtime = Session()
        app.state.runtime = runtime
        try:
            yield
        finally:
            if runtime.worker and runtime.worker.is_alive():
                await run_in_threadpool(runtime.worker.join)
            runtime.directory.cleanup()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if host not in allowed or (origin is not None and origin != "http://" + host):
            return JSONResponse({"error": "origin"}, 403)
        if request.method == "POST":
            if request.headers.get("x-refbake") != "1":
                return JSONResponse({"error": "request"}, 403)
            try:
                size = int(request.headers.get("content-length", "-1"))
            except ValueError:
                size = -1
            if size < 0 or size > 102_000_000:
                return JSONResponse({"error": "size"}, 413)
        response = await call_next(request)
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; connect-src 'self' blob: data:; font-src 'self' data:; "
            "object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/config")
    def config():
        return {
            "name": "RefBake",
            "provider": adapter_ready()
            and importlib.util.find_spec("torch") is not None,
        }

    @app.post("/api/jobs")
    async def submit(
        photo: Annotated[UploadFile, File()],
        model: Annotated[UploadFile | None, File()] = None,
        alpha: Annotated[UploadFile | None, File()] = None,
        size: int = Form(1024),
        keep: bool = Form(False),
        mask: str = Form("auto"),
        view: str = Form("auto"),
    ):
        runtime = app.state.runtime
        if not runtime.current.acquire(blocking=False):
            return JSONResponse({"error": "busy"}, 409)
        begun = False
        try:
            runtime.purge()
            opts = Options(size=size, shape=0 if keep else 1, mask=mask, view=view)
            opts.check()
            raw = await _bounded(photo, 28_000_000)
            glb = await _bounded(model, 64_000_000)
            matte = await _bounded(alpha, 9_000_000)
            key = uuid4().hex
            j = Job(Path(runtime.directory.name) / key)
            runtime.jobs[key] = j
            runtime.worker = threading.Thread(
                target=runtime.run, args=(j, raw, glb, matte, opts)
            )
            runtime.worker.start()
            begun = True
            return {"id": key}
        except ValueError:
            return JSONResponse({"error": "size"}, 400)
        finally:
            if not begun:
                runtime.current.release()

    @app.get("/api/jobs/{key}")
    def status(key: str):
        job = app.state.runtime.jobs.get(key)
        if not job:
            return JSONResponse({"error": "missing"}, 404)
        return {"stage": job.state, "error": job.error}

    @app.get("/api/jobs/{key}/{name}")
    def result(key: str, name: str):
        job = app.state.runtime.jobs.get(key)
        if not job or name not in FILES or job.state != "finished":
            return JSONResponse({"error": "missing"}, 404)
        return FileResponse(job.path / name)

    app.mount("/", StaticFiles(directory=static, html=True), name="studio")
    return app


def main(port=7861):
    import uvicorn

    uvicorn.run(
        studio(port),
        host="127.0.0.1",
        port=port,
        access_log=False,
        log_level="warning",
        proxy_headers=False,
    )
