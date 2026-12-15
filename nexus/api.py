import os
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from nexus.engine import NexusEngine
from nexus.training_manager import start_training, training_status, stop_training

ROOT=Path(__file__).resolve().parents[1]
checkpoint=os.getenv("NEXUS_CHECKPOINT",str(ROOT/"data/checkpoints/nexus.pt"))
device=os.getenv("NEXUS_DEVICE") or None
engine=NexusEngine(checkpoint,device)
app=FastAPI(title="NEXUS local AI",version="0.4.0")
origins=os.getenv("NEXUS_ALLOWED_ORIGINS","http://127.0.0.1:5173,http://localhost:5173").split(",")
app.add_middleware(CORSMiddleware,allow_origins=[x.strip() for x in origins if x.strip()],
 allow_methods=["GET","POST"],allow_headers=["Content-Type"])

class Message(BaseModel):
 role:Literal["user","assistant"]
 content:str=Field(max_length=20000)
class ChatRequest(BaseModel):
 message:str=Field(min_length=1,max_length=20000)
 history:list[Message]=Field(default_factory=list,max_length=30)
 mode:Literal["local"]="local"
class TrainingRequest(BaseModel):
 steps:int=Field(default=3000,ge=100,le=50000)
 ram_limit_gb:float=Field(default=10.0,ge=4.0,le=12.0)

@app.get("/health")
def health():
 return {"status":"ok","model_loaded":engine.ready,"model":engine.name,"device":str(engine.device)}

@app.post("/api/chat")
def chat(request:ChatRequest):
 if not engine.ready:
  raise HTTPException(status_code=503,detail="NEXUS checkpoint missing. Add corpus text and run training.")
 messages=[m.model_dump() for m in request.history]; messages.append({"role":"user","content":request.message})
 try: answer=engine.reply(messages)
 except Exception as exc: raise HTTPException(status_code=500,detail=f"Inference failed: {exc}") from exc
 return {"answer":answer,"model":engine.name,"mode":"local"}

@app.post("/api/training/start")
def begin_training(request:TrainingRequest):
 try: return start_training(request.steps,request.ram_limit_gb)
 except RuntimeError as exc: raise HTTPException(status_code=409,detail=str(exc)) from exc

@app.get("/api/training/status")
def get_training_status():
 status=training_status()
 # Reload promoted weights after a run finishes so the chat uses the newly accepted checkpoint.
 if not status["running"] and engine.path.is_file():
  try:
   stamp=engine.path.stat().st_mtime_ns
   if stamp!=getattr(engine,"_loaded_mtime_ns",None):
    engine.load()
    engine._loaded_mtime_ns=stamp
  except Exception as exc:
   status["reload_error"]=str(exc)
 return status

@app.post("/api/training/stop")
def halt_training():
 return stop_training()
