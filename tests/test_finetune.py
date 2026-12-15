import json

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
