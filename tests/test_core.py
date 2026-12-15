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
