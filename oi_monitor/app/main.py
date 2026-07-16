"""FastAPI application: REST + SSE endpoints, static UI, optional access gate."""
from __future__ import annotations

import asyncio
import hmac
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .dhan_client import DhanProvider
from .mock_provider import MockProvider
from .poller import ChainService
from .underlyings import get_underlying, list_underlyings

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def build_provider(settings):
    if settings.effective_mock:
        return MockProvider()
    return DhanProvider(
        access_token=settings.dhan_access_token,
        client_id=settings.dhan_client_id,
        min_interval=settings.poll_interval_seconds,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    provider = build_provider(settings)
    service = ChainService(provider, settings)
    await service.start()
    app.state.service = service
    app.state.settings = settings
    try:
        yield
    finally:
        await service.stop()


app = FastAPI(title="OI Monitor", version="1.0.0", lifespan=lifespan)


async def require_key(request: Request) -> None:
    """Gate requests when APP_ACCESS_KEY is configured.

    EventSource can't send custom headers, so the SSE route also accepts the key
    as a ``?key=`` query param. The key never appears in server-rendered HTML.
    """
    settings = request.app.state.settings
    if not settings.app_access_key:
        return
    provided = request.headers.get("x-app-key") or request.query_params.get("key") or ""
    # Compare bytes (constant-time); str compare_digest rejects non-ASCII keys.
    if not hmac.compare_digest(provided.encode("utf-8"), settings.app_access_key.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid or missing access key")


def _service(request: Request) -> ChainService:
    return request.app.state.service


@app.get("/api/config")
async def api_config(request: Request):
    """Public: lets the UI learn windows + whether an access key is required."""
    settings = request.app.state.settings
    svc = _service(request)
    return {
        "windows": list(svc.windows),
        "source": svc.source_name,
        "gated": bool(settings.app_access_key),
    }


@app.get("/api/underlyings", dependencies=[Depends(require_key)])
async def api_underlyings():
    return [u.model_dump() for u in list_underlyings()]


@app.get("/api/expiries", dependencies=[Depends(require_key)])
async def api_expiries(request: Request, underlying: str = Query(...)):
    u = get_underlying(underlying)
    if u is None:
        raise HTTPException(404, f"Unknown underlying: {underlying}")
    try:
        expiries = await _service(request).expiry_list(u)
    except Exception as exc:
        raise HTTPException(502, f"Failed to fetch expiries: {exc}")
    return {"underlying": u.key, "expiries": expiries}


@app.get("/api/chain", dependencies=[Depends(require_key)])
async def api_chain(
    request: Request, underlying: str = Query(...), expiry: str = Query(...)
):
    u = get_underlying(underlying)
    if u is None:
        raise HTTPException(404, f"Unknown underlying: {underlying}")
    snap = await _service(request).get_snapshot(u, expiry)
    return snap.model_dump()


@app.get("/api/stream", dependencies=[Depends(require_key)])
async def api_stream(
    request: Request, underlying: str = Query(...), expiry: str = Query(...)
):
    u = get_underlying(underlying)
    if u is None:
        raise HTTPException(404, f"Unknown underlying: {underlying}")
    service = _service(request)

    async def event_gen():
        yield ": connected\n\n"  # prime the stream
        try:
            async for snap in service.stream(u, expiry):
                yield f"data: {snap.model_dump_json()}\n\n"
        except asyncio.CancelledError:  # client disconnected
            raise

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disable proxy buffering (nginx/Render)
        },
    )


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


# --- Static UI (mounted last so /api/* wins) ---------------------------------
if STATIC_DIR.is_dir():

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
