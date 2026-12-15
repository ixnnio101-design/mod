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
    assert "--checkpoint-dir" in captured["args"]
    assert snapshot.exists()
    assert snapshot.read_bytes() == before
    assert snapshot.read_bytes() != finetune_manager.DATASET.read_bytes()



def test_finetune_stats_ignores_non_object_jsonl_records(tmp_path, monkeypatch):
    monkeypatch.setattr(finetune_manager, "DATA_DIR", tmp_path)
    monkeypatch.setattr(finetune_manager, "DATASET", tmp_path / "approved.jsonl")
    finetune_manager.DATASET.write_text(
        "[]\n" + json.dumps({"prompt": "Explain a constant", "answer": "A fixed value."}) + "\n",
        encoding="utf-8",
    )
    assert finetune_manager.stats()["examples"] == 1



def test_lora_checkpoint_round_trip_restores_optimizer_and_step(tmp_path):
    import torch
    from nexus.finetune_checkpoint import load_checkpoint, save_checkpoint

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    loss = model(torch.ones((1, 2))).sum()
    loss.backward()
    optimizer.step()
    metadata = {"model": "tiny-test", "dataset_sha256": "abc", "steps": 20}

    class AdapterSaver:
        def save_pretrained(self, path, safe_serialization=True):
            path.mkdir(parents=True)
            (path / "adapter_config.json").write_text("{}", encoding="utf-8")

    checkpoint = tmp_path / "checkpoint"
    save_checkpoint(
        checkpoint, model=AdapterSaver(), optimizer=optimizer, torch=torch,
        metadata=metadata, step=8, baseline_loss=1.25,
    )
    restored_optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    restored = load_checkpoint(
        checkpoint, expected_metadata=metadata, optimizer=restored_optimizer, torch=torch
    )

    assert restored["step"] == 8
    assert restored["baseline_loss"] == 1.25
    assert Path(restored["adapter_path"]).is_dir()
    assert restored_optimizer.state_dict()["state"]


def test_lora_checkpoint_rejects_changed_dataset_or_settings(tmp_path):
    import torch
    from nexus.finetune_checkpoint import load_checkpoint, save_checkpoint

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    class AdapterSaver:
        def save_pretrained(self, path, safe_serialization=True):
            path.mkdir(parents=True)
            (path / "adapter_config.json").write_text("{}", encoding="utf-8")

    checkpoint = tmp_path / "checkpoint"
    save_checkpoint(
        checkpoint, model=AdapterSaver(), optimizer=optimizer, torch=torch,
        metadata={"dataset_sha256": "original"}, step=5, baseline_loss=0.9,
    )
    try:
        load_checkpoint(
            checkpoint, expected_metadata={"dataset_sha256": "changed"},
            optimizer=torch.optim.AdamW(model.parameters(), lr=0.01), torch=torch,
        )
    except ValueError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("Mismatched checkpoint must not be resumed")
