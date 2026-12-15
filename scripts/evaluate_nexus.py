from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nexus.evaluation import score_case, summarize
from nexus.knowledge import KnowledgeBase
from nexus.model_manager import model


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a local, repeatable NEXUS answer benchmark.")
    parser.add_argument("--dataset", required=True, help="JSONL file with query and expected_contains fields")
    parser.add_argument("--report", default="data/evaluation/latest-report.json")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        parser.error(f"Dataset not found: {dataset_path}")
    cases = []
    for line_number, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            parser.error(f"Invalid JSON on line {line_number}: {exc}")
        if not isinstance(item, dict) or not isinstance(item.get("query"), str):
            parser.error(f"Line {line_number} must be an object with a string query")
        cases.append(item)
        if len(cases) >= max(1, min(args.limit, 1000)):
            break
    if not cases:
        parser.error("Dataset is empty")

    if not model.ready:
        model.start_install()
        deadline = time.monotonic() + 900
        while not model.ready and time.monotonic() < deadline:
            if model.status().get("state") == "error":
                raise RuntimeError(model.status().get("error") or "Model load failed")
            time.sleep(2)
    if not model.ready:
        raise RuntimeError("Model did not become ready within 15 minutes")

    knowledge = KnowledgeBase()
    results = []
    for index, case in enumerate(cases, 1):
        query = case["query"].strip()
        if not query:
            raise ValueError(f"Empty query in case {index}")
        passages = knowledge.search(query, limit=5)
        context = "\\n\\n".join(
            f"[{position}] {item['title']}\\nURL: {item['source_url']}\\n{item['content']}"
            for position, item in enumerate(passages, 1)
        )
        started = time.perf_counter()
        answer = model.reply([{"role": "user", "content": query}], context=context)
        latency = (time.perf_counter() - started) * 1000
        check = score_case(answer, case)
        results.append({
            "case": index, "query": query, "answer": answer,
            "latency_ms": round(latency, 2), "retrieved_chunks": len(passages),
            **check,
        })
        print(f"[{index}/{len(cases)}] {'PASS' if check['passed'] else 'FAIL'} {latency:.0f} ms")

    report = {
        "model": model.status(),
        "summary": summarize(results),
        "results": results,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Report: {report_path}")
    return 0 if report["summary"]["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
