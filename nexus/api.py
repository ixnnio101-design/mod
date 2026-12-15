import os
from pathlib import Path
from typing import Literal
from fastapi import FastAPI,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel,Field
from nexus.engine import NexusEngine
ROOT=Path(__file__).resolve().parents[1]
engine=NexusEngine(os.getenv("NEXUS_CHECKPOINT",str(ROOT/"data/checkpoints/nexus.pt")),os.getenv("NEXUS_DEVICE") or None)
app=FastAPI(title="NEXUS local AI",version="0.2.0")
origins=os.getenv("NEXUS_ALLOWED_ORIGINS","http://127.0.0.1:5173,http://localhost:5173").split(",")
app.add_middleware(CORSMiddleware,allow_origins=[x.strip() for x in origins if x.strip()],allow_methods=["GET","POST"],allow_headers=["Content-Type"])
class Message(BaseModel):
    role:Literal["user","assistant"]; content:str=Field(max_length=20000)
class ChatRequest(BaseModel):
    message:str=Field(min_length=1,max_length=20000); history:list[Message]=Field(default_factory=list,max_length=30); mode:Literal["local","hybrid"]="local"
@app.get("/health")
def health(): return {"status":"ok","model_loaded":engine.ready,"model":engine.name,"device":str(engine.device)}
@app.post("/api/chat")
def chat(req:ChatRequest):
    if not engine.ready: raise HTTPException(503,"NEXUS checkpoint missing. Train a model first; see README.")
    msgs=[m.model_dump() for m in req.history]+[{"role":"user","content":req.message}]
    try: answer=engine.reply(msgs)
    except Exception as exc: raise HTTPException(500,"Inference failed: "+str(exc)) from exc
    return {"answer":answer,"model":engine.name,"mode":req.mode}
