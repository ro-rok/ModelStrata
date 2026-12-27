import asyncio
import time
import uuid

import psutil
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import config, store
from app.ml.errors import PipelineError
from app.routes import case_studies, data, eda, export, groq, predict, recipe, session, train, upload
from app.utils.logger import log, request_id_var, session_id_var
from app.utils.rate_limiter import rate_limiter

app = FastAPI(title="ModelStrata API")

_requests_seen = 0
PIPELINE_STATUS = {"TOO_MANY_ROWS": 413}
MAX_JSON_BYTES = 256 * 1024


def _refuse(status: int, code: str, message: str, headers: dict | None = None, **extra) -> JSONResponse:
    return JSONResponse(status_code=status, headers=headers,
                        content={"detail": {"error": code, "message": message, **extra}})


@app.exception_handler(PipelineError)
async def pipeline_error(request: Request, exc: PipelineError):
    return _refuse(PIPELINE_STATUS.get(exc.code, 422), exc.code, exc.message, step_id=exc.step_id)


@app.exception_handler(store.ModelGone)
async def model_gone(request: Request, exc: store.ModelGone):
    return _refuse(404 if exc.code == "MODEL_NOT_FOUND" else 410, exc.code, exc.message)


def _limit(path: str) -> int:
    """How large a request body may be, judged before it is read."""
    if path.startswith("/upload"):
        return config.MAX_UPLOAD_BYTES + 64 * 1024
    if path.startswith("/predict"):
        return config.MAX_PREDICT_BYTES + 64 * 1024
    return MAX_JSON_BYTES


def _time_limit(path: str) -> int:
    """How many seconds a request may take."""
    if path.startswith("/case-studies/") and path.endswith("/live"):
        return config.LIVE_RUN_TIMEOUT
    return config.REQUEST_TIMEOUT_DEFAULT


@app.middleware("http")
async def add_request_context(request: Request, call_next):
    """Request ids, body size and rate limits, and a time limit."""
    global _requests_seen
    request_id = str(uuid.uuid4())
    request_id_var.set(request_id)
    session_id = request.query_params.get("session_id")
    session_id_var.set(session_id[:64] if session_id else None)
    path = request.url.path

    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > _limit(path):
        return _refuse(413, "FILE_TOO_LARGE", "The request is larger than this server accepts.")

    if request.method != "OPTIONS" and path not in ("/", "/ping", "/health"):
        upload_request = path.startswith("/upload")
        kind = "upload" if upload_request else "other"
        client_ip = request.client.host if request.client else "unknown"
        # The address is checked first: a refused caller must not create a bucket for every id it makes up.
        checks = [(client_ip, config.RATE_LIMIT_UPLOAD_PER_IP if upload_request
                   else config.RATE_LIMIT_OTHER_PER_IP)]
        if session_id:
            checks.append((session_id[:64], config.RATE_LIMIT_UPLOAD_PER_SESSION if upload_request
                           else config.RATE_LIMIT_OTHER_PER_SESSION))
        for identifier, limit in checks:
            allowed, info = rate_limiter.check_rate_limit(
                identifier=identifier, endpoint_type=kind, max_requests=limit, window_seconds=60)
            if not allowed:
                return _refuse(429, "RATE_LIMIT_EXCEEDED", "Too many requests. Wait a minute, then try again.",
                               headers={"Retry-After": str(max(1, info["reset"] - int(time.time())))})
        _requests_seen += 1
        if _requests_seen % 500 == 0:
            rate_limiter.cleanup_old_buckets(600)

    started = time.time()
    limit = _time_limit(path)
    try:
        response = await asyncio.wait_for(call_next(request), timeout=limit)
    except asyncio.TimeoutError:
        log.error("Request timeout", method=request.method, path=path)
        return _refuse(504, "REQUEST_TIMEOUT", f"The request took longer than {limit} seconds. " + (
            "Try again in a moment." if path.endswith("/live") else "Try a smaller table."))
    log.info("Request completed", method=request.method, path=path, status_code=response.status_code,
             duration_ms=round((time.time() - started) * 1000, 1))
    response.headers["X-Request-ID"] = request_id
    return response


class BodyLimit:
    """
    A declared Content-Length is checked above. A chunked body declares none, so it is counted as it
    arrives and refused once it passes the limit, then handed on unchanged.
    """

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH", "DELETE"):
            return await self.inner(scope, receive, send)
        headers = dict(scope["headers"])
        if b"content-length" in headers and b"transfer-encoding" not in headers:
            return await self.inner(scope, receive, send)
        limit, size, messages = _limit(scope["path"]), 0, []
        while True:
            message = await receive()
            messages.append(message)
            size += len(message.get("body", b""))
            if size > limit:
                return await _refuse(413, "FILE_TOO_LARGE", "The request is larger than this server accepts.")(
                    scope, receive, send)
            if message["type"] != "http.request" or not message.get("more_body"):
                break

        async def replay():
            return messages.pop(0) if messages else await receive()

        await self.inner(scope, replay, send)


app.add_middleware(BodyLimit)
# Added after the other middleware so that their refusals carry CORS headers too.
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)


@app.get("/")
async def root():
    return {"status": "ok", "message": "ModelStrata backend is running"}


@app.get("/ping")
def ping():
    return {"status": "ok"}


@app.get("/health")
def health():
    """Liveness and this process's memory use."""
    return {"status": "healthy",
            "process": {"memory_rss_mb": round(psutil.Process().memory_info().rss / 1024 / 1024, 1)}}


app.include_router(upload.router, prefix="/upload")
app.include_router(session.router, prefix="/session")
app.include_router(eda.router, prefix="/eda")
app.include_router(data.router, prefix="/data")
app.include_router(recipe.router, prefix="/recipe")
app.include_router(train.router, prefix="/train")
app.include_router(predict.router, prefix="/predict")
app.include_router(export.router, prefix="/export")
app.include_router(groq.router, prefix="/groq")
app.include_router(case_studies.router, prefix="/case-studies")
if config.ANIEXPLORER_ENABLED:
    from app.addons.aniexplorer import routes as aniexplorer

    app.include_router(aniexplorer.router, prefix="/aniexplorer")
