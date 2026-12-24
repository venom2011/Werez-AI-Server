import os
import secrets
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

LLAMA_BASE_URL = os.getenv("LLAMA_BASE_URL", "http://127.0.0.1:8081").rstrip("/")
API_KEY = os.getenv("WEREZ_API_KEY", "")
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="Werez AI Server", version="0.1.0")
origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "http://localhost:8000").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


def require_api_key(authorization: str | None = Header(default=None)) -> None:
    if not API_KEY or API_KEY == "replace-with-a-long-random-secret":
        raise HTTPException(status_code=503, detail="Server API key is not configured")
    expected = f"Bearer {API_KEY}"
    if not authorization or not secrets.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> JSONResponse:
    model_ok = False
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(f"{LLAMA_BASE_URL}/health")
            model_ok = response.is_success
    except httpx.HTTPError:
        pass
    return JSONResponse(
        {"status": "ok", "model_server": "ready" if model_ok else "starting_or_unavailable"},
        status_code=200 if model_ok else 503,
    )


@app.post("/v1/chat/completions", dependencies=[Depends(require_api_key)])
async def chat_completions(request: Request) -> Any:
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        raise HTTPException(status_code=400, detail="Expected a chat-completions object with messages[]")
    if payload.get("stream") is True:
        raise HTTPException(status_code=400, detail="Streaming is not supported in this initial server version; set stream=false")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
            upstream = await client.post(f"{LLAMA_BASE_URL}/v1/chat/completions", json=payload)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Model server unavailable: {type(exc).__name__}") from exc
    return JSONResponse(
        content=upstream.json() if upstream.content else {"detail": "Empty model response"},
        status_code=upstream.status_code,
    )
