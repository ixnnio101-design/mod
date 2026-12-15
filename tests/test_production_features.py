from nexus.evaluation import score_case, summarize
from nexus.telemetry import Telemetry
from nexus.knowledge import KnowledgeBase


def test_hybrid_retrieval_returns_phrase_signal_and_source_metadata(tmp_path):
    kb = KnowledgeBase(tmp_path / "knowledge.sqlite3")
    kb.add_document("https://example.org/a", "A", "Гибридный поиск объединяет точное совпадение фразы и ранжирование BM25. " * 25)
    kb.add_document("https://example.org/b", "B", "Поиск по базе знаний использует полнотекстовый индекс SQLite. " * 25)

    results = kb.search("гибридный поиск", limit=5)

    assert results
    assert results[0]["source_url"] == "https://example.org/a"
    assert results[0]["retrieval_score"] > 0
    assert "bm25" in results[0]["retrieval_methods"]
    assert "phrase" in results[0]["retrieval_methods"]


def test_hybrid_retrieval_diversifies_sources(tmp_path):
    kb = KnowledgeBase(tmp_path / "knowledge.sqlite3")
    kb.add_document("https://example.org/a", "A", "Нейронные сети и машинное обучение. " * 120)
    kb.add_document("https://example.org/b", "B", "Нейронные сети применяются для анализа данных. " * 120)

    results = kb.search("нейронные сети", limit=4)

    assert len(results) <= 4
    assert len({item["source_url"] for item in results}) >= 2


def test_telemetry_stores_metrics_without_message_content(tmp_path):
    telemetry = Telemetry(tmp_path / "telemetry.sqlite3")
    telemetry.record(
        request_id="abc123", success=True, latency_ms=125.5, backend="test",
        retrieved=3, input_chars=42, output_chars=100,
    )
    telemetry.record(
        request_id="def456", success=False, latency_ms=250, backend="test",
        retrieved=0, input_chars=12, output_chars=0,
    )

    result = telemetry.summary()

    assert result["requests"] == 2
    assert result["successful"] == 1
    assert result["failed"] == 1
    assert result["avg_retrieved_chunks"] == 1.5
    assert "Prompts and generated text are not stored." in result["privacy"]
    assert "answer text" not in str(result).lower()


def test_deterministic_evaluation_scoring():
    passed = score_case("Python supports async functions.", {
        "expected_contains": ["python", "async"],
        "expected_not_contains": ["JavaScript"],
        "require_citation": False,
    })
    failed = score_case("Python supports functions.", {
        "expected_contains": ["async"],
        "expected_not_contains": ["JavaScript"],
    })

    assert passed["passed"] is True
    assert failed["passed"] is False
    assert "missing_expected_terms" in failed["reasons"]


def test_evaluation_summary_handles_empty_and_nonempty_results():
    assert summarize([])["pass_rate"] is None
    summary = summarize([
        {"passed": True, "latency_ms": 100},
        {"passed": False, "latency_ms": 300},
    ])
    assert summary["cases"] == 2
    assert summary["pass_rate"] == 0.5
    assert summary["p95_latency_ms"] == 300
