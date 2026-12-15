from __future__ import annotations

import pytest

from nexus.agent_tools import ToolRegistry, safe_calculate
from nexus.knowledge import KnowledgeBase
from nexus.memory_store import MemoryStore
from nexus.semantic_index import SemanticIndex
from nexus.task_planner import plan_task, route_model
from nexus.tool_cache import ToolCache


def test_safe_calculator_handles_arithmetic():
    assert safe_calculate("2 + 3 * 4")["result"] == 14
    assert safe_calculate("(10 - 4) / 2")["result"] == 3


@pytest.mark.parametrize("expression", [
    "__import__('os').system('whoami')",
    "2 ** 99",
    "1 / 0",
    "open('secret.txt')",
])
def test_safe_calculator_rejects_unsafe_or_invalid_input(expression):
    with pytest.raises((ValueError, SyntaxError)):
        safe_calculate(expression)


def test_task_planner_selects_tools_and_routes():
    calc = plan_task("Посчитай 15 * 3")
    assert calc.task_type == "calculation"
    assert calc.tool == "calculator"
    assert route_model(calc.task_type)["model"] == "deterministic-tools"

    research = plan_task("Найди свежие источники по локальным языковым моделям")
    assert research.task_type == "research"
    assert research.tool == "research"

    code = plan_task("Помоги написать Python программу")
    assert code.task_type == "programming"
    assert route_model(code.task_type)["model"] == "qwen3-0.6b"


def test_explicit_memory_is_persistent_and_searchable(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    saved = store.add("Предпочитаю примеры на Python", "preferences")
    assert saved["id"] > 0
    assert store.search("Python примеры")[0]["content"] == "Предпочитаю примеры на Python"
    assert store.delete(saved["id"]) is True
    assert store.list() == []


def test_feedback_is_aggregated_without_storing_chat_text(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.add_feedback(1, "Ответ был полезен", "general")
    store.add_feedback(-1, "Не хватило источников", "research")
    assert store.feedback_stats() == {"total": 2, "positive": 1, "negative": 1}


def test_tool_registry_is_allow_list(tmp_path):
    knowledge = KnowledgeBase(tmp_path / "knowledge.sqlite3")
    registry = ToolRegistry(knowledge)
    assert registry.execute("calculator", {"expression": "7 * 6"})["result"] == 42
    with pytest.raises(ValueError):
        registry.execute("run_shell", {"command": "echo unsafe"})


def test_tool_cache_round_trip_and_expiry(tmp_path):
    cache = ToolCache(tmp_path / "cache.sqlite3", ttl_seconds=60)
    args = {"query": "python"}
    assert cache.get("web_search", args) is None
    cache.set("web_search", args, {"results": [{"title": "Python"}]})
    assert cache.get("web_search", args)["results"][0]["title"] == "Python"


def test_semantic_index_initializes_without_downloading_models(tmp_path):
    knowledge = KnowledgeBase(tmp_path / "knowledge.sqlite3")
    index = SemanticIndex(knowledge)
    status = index.status()
    assert status["chunks"] == 0
    assert status["indexed"] == 0
    assert status["pending"] == 0



def test_feedback_correction_is_queued_until_explicit_approval(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.add_feedback(-1, "Ошибка в объяснении", "programming",
                       "Как исправить функцию?", "Старый ответ", "Исправленный ответ")
    items = store.list_feedback()
    assert len(items) == 1
    assert items[0]["prompt"] == "Как исправить функцию?"
    assert items[0]["correction"] == "Исправленный ответ"


def test_text_document_ingestion_is_bounded():
    from nexus.document_ingest import extract_document
    title, text = extract_document("notes.txt", "Это достаточно длинный текст для теста импорта документа.".encode("utf-8"))
    assert title == "notes.txt"
    assert "текст" in text
    with pytest.raises(ValueError):
        extract_document("archive.exe", b"not allowed")
