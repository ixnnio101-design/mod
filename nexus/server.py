"""Minimal NEXUS API contract.

The model adapter is intentionally not faked. Until a real local model is wired in,
POST /api/chat returns a clear 503 response instead of generating placeholder answers.
"""
from __future__ import annotations

import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=100_000)
    conversation_id: str | None = None
    mode: Literal["local", "hybrid"] = "local"


class ChatResponse(BaseModel):
    answer: str
    conversation_id: str | None = None
    model: str


app = FastAPI(title="NEXUS API", version="0.1.0")
allowed_origins = os.getenv(
    "NEXUS_ALLOWED_ORIGINS",
    "http://127.0.0.1:5173,http://localhost:5173",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins if origin.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
async def health() -> dict[str, object]:
    # The real model adapter will set NEXUS_MODEL_READY only after loading succeeds.
    ready = os.getenv("NEXUS_MODEL_READY", "0") == "1"
    return {
        "status": "ok",
        "model_loaded": ready,
        "model": os.getenv("NEXUS_MODEL_NAME", "not-configured"),
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    if os.getenv("NEXUS_MODEL_READY", "0") != "1":
        raise HTTPException(
            status_code=503,
            detail="Локальная модель ещё не подключена. API доступен, но inference adapter пока не настроен.",
        )

    # Deliberately fail closed until a real inference adapter is implemented.
    # Do not set NEXUS_MODEL_READY=1 without wiring and testing that adapter.
    raise HTTPException(
        status_code=501,
        detail="Модель отмечена как готовая, но inference adapter ещё не реализован.",
    )
