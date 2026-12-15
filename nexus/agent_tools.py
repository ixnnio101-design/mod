from __future__ import annotations

import ast
import operator
from typing import Any

from ddgs import DDGS

from nexus.knowledge import KnowledgeBase
from nexus.research import research_topic


_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_calculate(expression: str) -> dict:
    expression = expression.strip()
    if not expression or len(expression) > 160:
        raise ValueError("Выражение пустое или слишком длинное.")
    if not all(ch in "0123456789.+-*/()% \t" for ch in expression):
        raise ValueError("Калькулятор принимает только арифметические выражения.")
    tree = ast.parse(expression, mode="eval")

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            value = float(node.value)
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 8:
                raise ValueError("Слишком большая степень.")
            value = _BINOPS[type(node.op)](left, right)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            value = _UNARY[type(node.op)](visit(node.operand))
        else:
            raise ValueError("Недопустимая операция.")
        if abs(value) > 1e100:
            raise ValueError("Результат слишком велик.")
        return value

    try:
        result = visit(tree)
    except ZeroDivisionError as exc:
        raise ValueError("Деление на ноль.") from exc
    if not isinstance(result, (int, float)):
        raise ValueError("Не удалось вычислить выражение.")
    return {"expression": expression, "result": result}


class ToolRegistry:
    """Explicit allow-list. No shell, arbitrary Python, filesystem or URL fetch tool."""

    def __init__(self, knowledge: KnowledgeBase):
        self.knowledge = knowledge

    def execute(self, name: str, arguments: dict[str, Any]) -> dict:
        if not isinstance(arguments, dict):
            raise ValueError("Аргументы инструмента должны быть объектом.")
        if name == "calculator":
            return safe_calculate(str(arguments.get("expression", "")))
        if name == "knowledge_search":
            query = str(arguments.get("query", "")).strip()
            if not query or len(query) > 400:
                raise ValueError("Запрос поиска должен содержать 1–400 символов.")
            return {"results": self.knowledge.search(query, limit=6)}
        if name == "web_search":
            query = str(arguments.get("query", "")).strip()
            if not query or len(query) > 400:
                raise ValueError("Запрос поиска должен содержать 1–400 символов.")
            rows = list(DDGS().text(query, max_results=5))
            return {"results": [
                {"title": str(x.get("title", ""))[:300],
                 "url": str(x.get("href") or x.get("url") or ""),
                 "snippet": str(x.get("body") or x.get("snippet") or "")[:1200]}
                for x in rows if x.get("href") or x.get("url")
            ]}
        if name == "research":
            query = str(arguments.get("query", "")).strip()
            if not query or len(query) > 400:
                raise ValueError("Тема исследования должна содержать 1–400 символов.")
            return research_topic(query, self.knowledge, max_results=5)
        raise ValueError(f"Инструмент '{name}' не разрешён.")
