import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from nexus.knowledge import KnowledgeBase
from nexus.model_manager import model as local_model
from nexus.research import research_topic
from nexus.training_manager import start_training, training_status, stop_training

ROOT = Path(__file__).resolve().parents[1]
knowledge = KnowledgeBase()
app = FastAPI(title="NEXUS local AI", version="0.5.0")
origins = os.getenv("NEXUS_ALLOWED_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[x.strip() for x in origins if x.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    history: list[Message] = Field(default_factory=list, max_length=30)
    mode: Literal["local"] = "local"


class TrainingRequest(BaseModel):
    steps: int = Field(default=3000, ge=100, le=50000)
    ram_limit_gb: float = Field(default=10.0, ge=4.0, le=12.0)



class PracticeRequest(BaseModel):
    topic: str = Field(min_length=2, max_length=400)


class PracticeCheckRequest(BaseModel):
    task: str = Field(min_length=2, max_length=4000)
    answer: str = Field(min_length=1, max_length=8000)

class ResearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=400)
    max_results: int = Field(default=5, ge=1, le=8)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": local_model.ready,
        "model": local_model.status(),
        "knowledge": knowledge.stats(),
    }


@app.get("/api/model/status")
def model_status():
    return local_model.status()


@app.post("/api/model/install")
def install_model():
    return local_model.start_install()


@app.post("/api/chat")
def chat(request: ChatRequest):
    if not local_model.ready:
        raise HTTPException(
            status_code=503,
            detail="Предварительно обученная модель ещё не установлена. Открой вкладку «Обучение» и нажми «Установить модель».",
        )
    messages = [m.model_dump() for m in request.history]
    messages.append({"role": "user", "content": request.message})
    passages = knowledge.search(request.message, limit=5)
    context = ""
    if passages:
        context = "\n\n".join(
            f"[{i}] {item['title']}\nURL: {item['source_url']}\n{item['content']}"
            for i, item in enumerate(passages, 1)
        )
    try:
        answer = local_model.reply(messages, context=context)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Local inference failed: {exc}") from exc
    sources = []
    for i, item in enumerate(passages, 1):
        if not any(x["url"] == item["source_url"] for x in sources):
            sources.append({"id": i, "title": item["title"], "url": item["source_url"]})
    return {"answer": answer, "model": local_model.status()["model"], "mode": "local", "sources": sources}


@app.post("/api/research")
def research(request: ResearchRequest):
    try:
        return research_topic(request.query, knowledge, request.max_results)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Поиск или загрузка материалов не удались: {exc}") from exc



@app.post("/api/practice/generate")
def generate_practice(request: PracticeRequest):
    if not local_model.ready:
        raise HTTPException(status_code=503, detail="Сначала установи локальную модель.")
    passages = knowledge.search(request.topic, limit=5)
    if not passages:
        raise HTTPException(status_code=404, detail="В базе пока нет материалов по этой теме. Сначала исследуй тему.")
    context = "\\n\\n".join(
        f"[{i}] {p['title']}\\n{p['content']}" for i, p in enumerate(passages, 1)
    )
    prompt = (
        "Составь одно содержательное практическое задание по теме: " + request.topic
        + ". Опирайся на материалы. Не показывай решение и правильный ответ. "
        + "Укажи условие, что требуется сделать и критерии хорошего ответа."
    )
    try:
        task = local_model.reply([{"role": "user", "content": prompt}], context=context)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Не удалось создать задание: {exc}") from exc
    return {
        "task": task,
        "topic": request.topic,
        "sources": [{"title": p["title"], "url": p["source_url"]} for p in passages],
    }


@app.post("/api/practice/check")
def check_practice(request: PracticeCheckRequest):
    if not local_model.ready:
        raise HTTPException(status_code=503, detail="Сначала установи локальную модель.")
    passages = knowledge.search(request.task, limit=5)
    context = "\\n\\n".join(
        f"[{i}] {p['title']}\\n{p['content']}" for i, p in enumerate(passages, 1)
    )
    prompt = (
        "Проверь ответ ученика на задание. Не ставь школьную оценку и не выдавай уверенность "
        "там, где источников мало. Раздели ответ на: что верно, что требует исправления, "
        "чего не хватает, пример улучшения.\\nЗадание:\\n" + request.task
        + "\\nОтвет ученика:\\n" + request.answer
    )
    try:
        feedback = local_model.reply([{"role": "user", "content": prompt}], context=context)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Не удалось проверить ответ: {exc}") from exc
    return {
        "feedback": feedback,
        "sources": [{"title": p["title"], "url": p["source_url"]} for p in passages],
        "note": "Автоматическая обратная связь модели, не независимая экспертная оценка.",
    }


@app.get("/api/knowledge/search")
def search_knowledge(query: str = Query(min_length=1, max_length=400)):
    return {"results": knowledge.search(query, limit=8), "stats": knowledge.stats()}


@app.get("/api/knowledge/stats")
def knowledge_stats():
    return knowledge.stats()


@app.post("/api/training/start")
def begin_training(request: TrainingRequest):
    try:
        return start_training(request.steps, request.ram_limit_gb)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/training/status")
def get_training_status():
    return training_status()


@app.post("/api/training/stop")
def halt_training():
    return stop_training()
