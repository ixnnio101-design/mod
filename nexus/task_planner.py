from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class TaskPlan:
    task_type: str
    steps: tuple[str, ...]
    tool: str | None = None
    tool_args: dict | None = None
    system_hint: str = ""


def plan_task(message: str) -> TaskPlan:
    """Small-model-friendly intent router. It never executes model-generated code."""
    text = message.strip()
    lowered = text.casefold()

    calculation_markers = ("посчитай", "вычисли", "сколько будет", "calculate", "compute")
    if any(marker in lowered for marker in calculation_markers):
        expression = text
        for marker in calculation_markers:
            index = lowered.find(marker)
            if index >= 0:
                tail = text[index + len(marker):]
                match = re.search(r"[0-9][0-9\\s()+\\-*/%.]*", tail)
                expression = match.group(0).strip() if match else tail.strip(" :—=?")
                break
        return TaskPlan(
            task_type="calculation",
            steps=("Проверить арифметическое выражение", "Вычислить безопасным калькулятором", "Объяснить результат"),
            tool="calculator",
            tool_args={"expression": expression},
            system_hint="Покажи вычисление прозрачно. Не меняй результат инструмента.",
        )

    research_markers = ("найди", "поищи", "исследуй", "актуальн", "последние данные", "источники", "search the web", "research")
    if any(marker in lowered for marker in research_markers):
        return TaskPlan(
            task_type="research",
            steps=("Найти свежие публичные источники", "Сохранить найденные материалы в базу знаний", "Сформировать ответ с источниками"),
            tool="research",
            tool_args={"query": text},
            system_hint="Отделяй подтверждённые сведения от выводов. Указывай URL источников.",
        )

    code_markers = ("напиши код", "исправь код", "программ", "python", "javascript", "java", "c++", "код")
    if any(marker in lowered for marker in code_markers):
        return TaskPlan(
            task_type="programming",
            steps=("Определить требования и ограничения", "Спроектировать минимальное решение", "Проверить крайние случаи"),
            system_hint="Работай как инженер ПО: указывай допущения, совместимость, ошибки и тесты. Не утверждай, что код запускался, если он не запускался.",
        )

    return TaskPlan(
        task_type="general",
        steps=("Определить цель запроса", "Подобрать релевантные знания и инструменты", "Подготовить ответ и проверить согласованность"),
        system_hint="Отвечай точно, отмечай неопределённость и не выдумывай выполненные действия.",
    )


# Model routing is deliberately capability-aware: until extra model weights are
# installed, all routes fall back to the one available local model.
ROUTES = {
    "general": {"model": "qwen3-0.6b", "temperature": 0.25, "max_tokens": 700},
    "research": {"model": "qwen3-0.6b", "temperature": 0.15, "max_tokens": 900},
    "programming": {"model": "qwen3-0.6b", "temperature": 0.10, "max_tokens": 1100},
    "calculation": {"model": "deterministic-tools", "temperature": 0.0, "max_tokens": 200},
}


def route_model(task_type: str) -> dict:
    return dict(ROUTES.get(task_type, ROUTES["general"]))
