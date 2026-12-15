import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from nexus.engine import NexusEngine


ROOT = Path(__file__).resolve().parents[1]
checkpoint = os.getenv("NEXUS_CHECKPOINT", str(ROOT / "data/checkpoints/nexus.pt"))
device = os.getenv("NEXUS_DEVICE") or None
engine = NexusEngine(checkpoint, device)

app = FastAPI(title="NEXUS local AI", version="0.3.0")
origins = os.getenv(
    "NEXUS_ALLOWED_ORIGINS",
    "http://127.0.0.1:5173,http://localhost:5173",
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in origins if origin.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    history: list[Message] = Field(default_factory=list, max_length=30)
    # Hybrid is intentionally not accepted until a real remote provider exists.
    mode: Literal["local"] = "local"


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": engine.ready,
        "model": engine.name,
        "device": str(engine.device),
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    if not engine.ready:
        raise HTTPException(
            status_code=503,
            detail="NEXUS checkpoint missing. Train a model first; see README.",
        )
    messages = [item.model_dump() for item in request.history]
    messages.append({"role": "user", "content": request.message})
    try:
        answer = engine.reply(messages)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    return {"answer": answer, "model": engine.name, "mode": "local"}
