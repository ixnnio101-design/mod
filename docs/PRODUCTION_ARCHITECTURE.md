# NEXUS production architecture notes

This document records the engineering direction behind the production-modernization branch. It distinguishes implemented controls from future work.

## Implemented in this branch

- **Hybrid lexical retrieval:** SQLite FTS5 BM25 retrieval is fused with exact-phrase retrieval using reciprocal-rank fusion. Results are diversified across source URLs so one page is less likely to occupy the whole context window.
- **Evidence budget:** the local model receives a bounded evidence block (2,200 characters) rather than an unbounded retrieval dump. Retrieved pages remain untrusted data, never instructions.
- **Operational telemetry:** chat request latency, success/failure, backend name, retrieved-chunk count, and character counts are stored locally. Prompt and answer contents are deliberately not persisted. The API exposes aggregate metrics at `GET /api/ops/metrics`.
- **Repeatable evaluation:** `scripts/evaluate_nexus.py` runs a user-curated JSONL benchmark against the currently installed local model and writes a JSON report. Checks are deterministic string/citation checks, not an LLM judging itself.
- **Regression tests:** hybrid retrieval, source diversification, telemetry privacy, and deterministic evaluation are covered by automated tests.

## Running a benchmark

Create a JSONL file with one case per line:

```json
{"query":"What does BM25 rank?","expected_contains":["ranking"],"expected_not_contains":["guaranteed correct"]}
{"query":"Explain this saved source","expected_contains":["evidence"],"require_citation":true}
```

Then run:

```bash
python scripts/evaluate_nexus.py --dataset data/evaluation/my-cases.jsonl --report data/evaluation/report.json
```

The benchmark may load the local model if it is not already running. A case passes only when all required terms are present, forbidden terms are absent, and a citation marker is present when required. This is a regression harness, not a measure of general intelligence. Build a domain-specific test set with reviewed reference answers before using results to make business claims.

## Production design principles

1. **Separate knowledge from weights.** RAG updates the searchable knowledge store; supervised LoRA updates model parameters only from reviewed examples. Neither process should silently promote arbitrary web content into training data.
2. **Measure before optimizing.** Track quality, latency, memory, and retrieval coverage separately. A faster response is not necessarily a better response.
3. **Keep autonomy bounded.** Search and read operations can be automated; irreversible external actions should require explicit user approval and scoped permissions.
4. **Treat external content as hostile input.** Retrieved pages can contain prompt injection. Delimit evidence, preserve source provenance, validate tool arguments in code, and do not let retrieved text grant capabilities.
5. **Use independent evaluation.** A model should not be the sole judge of its own improvement. Prefer curated test cases, deterministic checks where possible, and human review for semantic quality.
6. **Keep a rollback path.** Model adapters and knowledge changes need versioning, backups, and tested recovery procedures.

## Research basis

- Bhardwaj et al., *Agentic workflows in large language models: a comprehensive review of architectures, planning strategies, and real-world applications* (2026): highlights tool-use architecture, hybrid memory, long-horizon evaluation, prompt injection, memory poisoning, and the need for capability-based security. https://link.springer.com/article/10.1007/s10791-026-10743-4
- Nandi et al., *Retrieval-augmented generation (RAG): a comprehensive survey of architectures, optimization strategies, and open challenges* (2026): emphasizes that BM25 remains a strong baseline, retrieval quality and answer faithfulness are different metrics, and reranking quality gains have latency/memory costs. https://link.springer.com/article/10.1007/s44163-026-02859-9
- Chen et al., *On-device large language models: a survey of model compression and system optimization* (2026): frames deployment as an accuracy/latency/energy/memory trade-off and discusses quantization, LoRA, KV-cache management, and edge constraints. https://link.springer.com/article/10.1007/s10462-026-11538-1
- Mainardi et al., *An Empirical Study of Speculative Decoding for Small Language Models* (EACL 2026): finds that speculative decoding overhead can dominate for small models, so it should not be adopted without measurement. https://aclanthology.org/2026.eacl-long.255/

## Not yet production-ready

- The default Qwen3 0.6B model remains a small local model. Retrieval and telemetry improve the surrounding system, not its underlying reasoning capacity.
- The current retrieval stack is hybrid lexical/phrase search, not semantic vector retrieval. A multilingual embedding model and reranker should only be added after a representative local benchmark proves a quality gain that justifies their RAM/VRAM cost.
- The deterministic evaluator cannot reliably judge semantic correctness, nuanced reasoning, or factual completeness. Human-reviewed domain-specific evaluation is still required.
- The local API is designed for one trusted machine. It does not yet include multi-user authentication, tenant isolation, secrets management, or hardened remote deployment.
- No live model download, real inference, LoRA training, or user's-PC load test is performed by CI.
