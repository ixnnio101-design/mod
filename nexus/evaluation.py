from __future__ import annotations

from statistics import mean
import math


def score_case(answer: str, case: dict) -> dict:
    """Deterministic checks only; deliberately does not use an LLM as its own judge."""
    answer = (answer or "").strip()
    text = answer.casefold()
    required = case.get("expected_contains", [])
    forbidden = case.get("expected_not_contains", [])
    if not isinstance(required, list) or not isinstance(forbidden, list):
        raise ValueError("expected_contains and expected_not_contains must be lists")
    missing = [str(term) for term in required if str(term).casefold() not in text]
    present_forbidden = [str(term) for term in forbidden if str(term).casefold() in text]
    citation_required = bool(case.get("require_citation", False))
    citation_ok = (not citation_required) or ("[" in answer and "]" in answer)
    reasons = []
    if not answer.strip():
        reasons.append("empty_answer")
    if missing:
        reasons.append("missing_expected_terms")
    if present_forbidden:
        reasons.append("forbidden_terms_present")
    if not citation_ok:
        reasons.append("citation_missing")
    return {
        "passed": bool(answer) and not missing and not present_forbidden and citation_ok,
        "missing_expected": missing,
        "forbidden_present": present_forbidden,
        "citation_required": citation_required,
        "citation_ok": citation_ok,
        "reasons": reasons,
    }


def summarize(results: list[dict]) -> dict:
    total = len(results)
    latencies = sorted(float(item.get("latency_ms", 0)) for item in results)
    p95 = latencies[min(len(latencies) - 1, math.ceil(len(latencies) * 0.95) - 1)] if latencies else 0
    return {
        "cases": total,
        "passed": sum(bool(item.get("passed")) for item in results),
        "failed": sum(not bool(item.get("passed")) for item in results),
        "pass_rate": round(sum(bool(item.get("passed")) for item in results) / total, 4) if total else None,
        "average_latency_ms": round(mean(latencies), 2) if latencies else 0,
        "p95_latency_ms": round(p95, 2),
        "evaluation_type": "deterministic string and citation checks; not a semantic quality score",
    }
