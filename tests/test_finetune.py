import json
from pathlib import Path

from nexus import finetune_manager


def test_finetune_examples_are_deduplicated(tmp_path, monkeypatch):
    monkeypatch.setattr(finetune_manager, "DATA_DIR", tmp_path)
    monkeypatch.setattr(finetune_manager, "DATASET", tmp_path / "approved.jsonl")
    monkeypatch.setattr(finetune_manager, "ADAPTER_DIR", tmp_path / "adapter")
    first = finetune_manager.add_example("Explain gravity", "Gravity is an interaction.")
    second = finetune_manager.add_example("Explain gravity", "Gravity is an interaction.")
    assert first["added"] is True
    assert second["added"] is False
    assert finetune_manager.stats()["examples"] == 1


def test_finetune_example_rejects_empty_content(tmp_path, monkeypatch):
    monkeypatch.setattr(finetune_manager, "DATA_DIR", tmp_path)
    monkeypatch.setattr(finetune_manager, "DATASET", tmp_path / "approved.jsonl")
    try:
        finetune_manager.add_example(" ", " ")
    except ValueError:
        return
    raise AssertionError("Empty examples must be rejected")


def test_finetune_dataset_is_jsonl(tmp_path, monkeypatch):
    monkeypatch.setattr(finetune_manager, "DATA_DIR", tmp_path)
    monkeypatch.setattr(finetune_manager, "DATASET", tmp_path / "approved.jsonl")
    finetune_manager.add_example("Что такое масса?", "Масса — физическая величина.")
    row = json.loads((tmp_path / "approved.jsonl").read_text(encoding="utf-8"))
    assert row["prompt"] == "Что такое масса?"
    assert row["answer"].startswith("Масса")


def test_api_exposes_real_finetuning_routes():
    from nexus.api import app

    paths = {route.path for route in app.routes}
    assert "/api/finetune/examples" in paths
    assert "/api/finetune/status" in paths
    assert "/api/finetune/start" in paths
    assert "/api/finetune/stop" in paths



def test_adapter_rollback_swaps_current_and_previous_versions(tmp_path, monkeypatch):
    current = tmp_path / "adapter"
    previous = tmp_path / "adapter.previous"
    current.mkdir()
    previous.mkdir()
    (current / "adapter_config.json").write_text('{"version":"new"}', encoding="utf-8")
    (previous / "adapter_config.json").write_text('{"version":"old"}', encoding="utf-8")
    monkeypatch.setattr(finetune_manager, "ADAPTER_DIR", current)
    monkeypatch.setattr(finetune_manager, "PREVIOUS_ADAPTER_DIR", previous)
    monkeypatch.setattr(finetune_manager, "_process", None)

    result = finetune_manager.rollback_adapter()

    assert result["rolled_back"] is True
    assert '"old"' in (current / "adapter_config.json").read_text(encoding="utf-8")
    assert '"new"' in (previous / "adapter_config.json").read_text(encoding="utf-8")



def test_finetune_uses_immutable_dataset_snapshot(tmp_path, monkeypatch):
    class FakeProcess:
        pid = 12345
        def poll(self):
            return None

    captured = {}
    def fake_popen(args, **kwargs):
        captured["args"] = args
        return FakeProcess()

    monkeypatch.setattr(finetune_manager, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(finetune_manager, "DATASET", tmp_path / "data" / "approved.jsonl")
    monkeypatch.setattr(finetune_manager, "RUN_DIR", tmp_path / "runs")
    monkeypatch.setattr(finetune_manager, "ADAPTER_DIR", tmp_path / "adapter")
    monkeypatch.setattr(finetune_manager, "_process", None)
    monkeypatch.setattr(finetune_manager, "_log_path", None)
    finetune_manager.DATA_DIR.mkdir(parents=True)
    finetune_manager.DATASET.write_text(
        "".join(json.dumps({"prompt": f"Question {i}", "answer": f"Answer {i}"}) + "\n" for i in range(50)),
        encoding="utf-8",
    )
    monkeypatch.setattr(finetune_manager.subprocess, "Popen", fake_popen)

    result = finetune_manager.start_finetuning(steps=10)
    snapshot = Path(captured["args"][captured["args"].index("--dataset") + 1])
    before = snapshot.read_bytes()
    finetune_manager.add_example("An additional question", "An additional answer")

    assert result["started"] is True
    assert snapshot.exists()
    assert snapshot.read_bytes() == before
    assert snapshot.read_bytes() != finetune_manager.DATASET.read_bytes()



def test_finetune_stats_ignores_non_object_jsonl_records(tmp_path, monkeypatch):
    monkeypatch.setattr(finetune_manager, "DATA_DIR", tmp_path)
    monkeypatch.setattr(finetune_manager, "DATASET", tmp_path / "approved.jsonl")
    finetune_manager.DATASET.write_text(
        "[]\\n" + json.dumps({"prompt": "Explain a constant", "answer": "A fixed value."}) + "\\n",
        encoding="utf-8",
    )
    assert finetune_manager.stats()["examples"] == 1
