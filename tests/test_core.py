import torch

from nexus.config import ModelConfig
from nexus.model import NexusLM
from nexus.tokenizer import CharacterTokenizer


def test_character_tokenizer_round_trip_for_russian():
    text = "NEXUS — проверка русского текста: ёжик 🛰"
    tokenizer = CharacterTokenizer.train(text)
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_character_tokenizer_unknown_character():
    tokenizer = CharacterTokenizer.train("abc")
    assert tokenizer.encode("z") == [0]
    assert tokenizer.decode([0]) == "�"


def test_tokenizer_checkpoint_round_trip():
    tokenizer = CharacterTokenizer.train("Привет, NEXUS!")
    restored = CharacterTokenizer.from_dict(tokenizer.to_dict())
    assert restored.decode(restored.encode("Привет, NEXUS!")) == "Привет, NEXUS!"


def test_model_forward():
    config = ModelConfig(vocab_size=32, dim=32, n_layers=2, n_heads=4, seq_len=16)
    model = NexusLM(config)
    ids = torch.randint(0, config.vocab_size, (2, 16))
    logits, loss = model(ids, ids)
    assert logits.shape == (2, 16, config.vocab_size)
    assert torch.isfinite(loss)


def test_context_limit():
    model = NexusLM(ModelConfig(vocab_size=8, dim=32, n_layers=1, n_heads=4, seq_len=8))
    try:
        model(torch.zeros((1, 9), dtype=torch.long))
    except ValueError:
        return
    raise AssertionError("Expected context length validation")


def test_invalid_vocabulary_size():
    try:
        ModelConfig(vocab_size=1).validate()
    except ValueError:
        return
    raise AssertionError("Expected vocabulary size validation")


def test_training_script_smoke(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "sample.txt").write_text("Привет, NEXUS. " * 100, encoding="utf-8")
    checkpoint = tmp_path / "nexus.pt"
    result = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "train.py"),
            "--data", str(corpus),
            "--out", str(checkpoint),
            "--steps", "1",
            "--eval-every", "1",
            "--seq-len", "16",
            "--dim", "16",
            "--layers", "1",
            "--heads", "4",
            "--batch-size", "1",
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert checkpoint.is_file()


def test_resume_training_keeps_checkpoint_when_candidate_not_better(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "data.txt").write_text("Это небольшой учебный корпус для проверки NEXUS. " * 80, encoding="utf-8")
    checkpoint = tmp_path / "model.pt"
    base = [sys.executable, str(root / "scripts" / "train.py"), "--data", str(corpus),
            "--out", str(checkpoint), "--steps", "2", "--eval-every", "1",
            "--seq-len", "16", "--dim", "16", "--layers", "1", "--heads", "4", "--batch-size", "1"]
    first = subprocess.run(base, cwd=root, capture_output=True, text=True, timeout=60)
    assert first.returncode == 0, first.stdout + first.stderr
    assert checkpoint.is_file()
    before = torch.load(checkpoint, map_location="cpu", weights_only=True)
    second = subprocess.run(base + ["--resume"], cwd=root, capture_output=True, text=True, timeout=60)
    assert second.returncode == 0, second.stdout + second.stderr
    after = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert after["step"] >= before["step"]
    assert "Quality gate:" in second.stdout


def test_knowledge_base_splits_and_deduplicates(tmp_path):
    from nexus.knowledge import KnowledgeBase

    db = KnowledgeBase(tmp_path / "knowledge.sqlite3")
    text = "Нейронные сети обучаются на данных. " * 120
    first = db.add_document("https://example.org/ai", "AI basics", text)
    second = db.add_document("https://example.org/ai", "AI basics", text)
    assert first > 1
    assert second == 0
    assert db.stats()["sources"] == 1
    assert db.stats()["chunks"] == first
    results = db.search("нейронные сети данные", limit=3)
    assert results
    assert results[0]["source_url"] == "https://example.org/ai"


def test_knowledge_base_empty_query_returns_no_results(tmp_path):
    from nexus.knowledge import KnowledgeBase

    db = KnowledgeBase(tmp_path / "knowledge.sqlite3")
    assert db.search("!!!") == []


def test_research_rejects_local_urls():
    from nexus.research import validate_public_url

    try:
        validate_public_url("http://127.0.0.1:8000/private")
    except ValueError:
        return
    raise AssertionError("Local/private URLs must be rejected")


def test_local_model_reports_missing_without_loading_runtime():
    from nexus.local_model import LocalModel

    model = LocalModel()
    assert model.ready is False
    assert model.status()["state"] in {"not_installed", "downloaded"}


def test_api_exposes_model_research_practice_and_resource_routes():
    from nexus.api import app

    paths = {route.path for route in app.routes}
    assert "/api/model/install" in paths
    assert "/api/research" in paths
    assert "/api/practice/generate" in paths
    assert "/api/practice/check" in paths
    assert "/api/system/resources" in paths



def test_local_model_bounds_history_and_retrieved_context():
    from nexus.local_model import LocalModel

    captured = {}
    class FakeLlama:
        def create_chat_completion(self, messages, **kwargs):
            captured["messages"] = messages
            return {"choices": [{"message": {"content": "ok"}}]}

    model = LocalModel()
    model._model = FakeLlama()
    model._backend = "llama.cpp GGUF"
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": str(i) * 5000}
        for i in range(12)
    ]
    assert model.reply(history, context="K" * 10000) == "ok"

    payload = captured["messages"]
    assert len(payload) <= 9
    assert sum(len(item["content"]) for item in payload[1:]) <= 1000
    assert payload[-1]["content"].endswith("11" * 500)
    assert len(payload[0]["content"]) < 2400



def test_local_model_falls_back_to_gguf_when_adapter_load_fails(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    from nexus import local_model as local_model_module

    class FakeLlama:
        def create_chat_completion(self, **kwargs):
            return {"choices": [{"message": {"content": "base model ready"}}]}

    fake_backend = ModuleType("llama_cpp")
    fake_backend.llama_supports_gpu_offload = lambda: False
    fake_backend.Llama = lambda **kwargs: FakeLlama()
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_backend)

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(local_model_module, "ADAPTER_DIR", adapter_dir)

    model = local_model_module.LocalModel()
    model.model_path = tmp_path / "base.gguf"
    model.model_path.write_bytes(b"test model placeholder")
    monkeypatch.setattr(
        model, "_load_hf_adapter",
        lambda: (_ for _ in ()).throw(RuntimeError("adapter load failure")),
    )

    model._install_worker()

    assert model.ready is True
    assert model.status()["backend"] == "llama.cpp GGUF"
    assert "adapter load failure" in model.status()["error"]
    assert model.reply([{"role": "user", "content": "hello"}]) == "base model ready"



def test_api_health_and_resource_endpoints_smoke():
    from fastapi.testclient import TestClient
    from nexus.api import app

    client = TestClient(app)
    health = client.get("/health")
    resources = client.get("/api/system/resources")
    model = client.get("/api/model/status")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert resources.status_code == 200
    assert "system_ram_total_gb" in resources.json()
    assert model.status_code == 200
    assert "state" in model.json()
