from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any


def checkpoint_candidates(directory: Path) -> list[Path]:
    """Return the newest complete checkpoint, preferring the primary slot."""
    primary = directory
    previous = directory.with_name(directory.name + ".previous")
    candidates = []
    for path in (primary, previous):
        if (path / "metadata.json").is_file() and (path / "optimizer.pt").is_file():
            candidates.append(path)
    return candidates


def find_checkpoint(directory: Path) -> Path | None:
    candidates = checkpoint_candidates(directory)
    if not candidates:
        return None
    # The primary slot is the newest unless a save was interrupted mid-rotation.
    primary = directory
    if primary in candidates:
        return primary
    return candidates[0]


def save_checkpoint(
    directory: Path,
    *,
    model: Any,
    optimizer: Any,
    torch: Any,
    metadata: dict,
    step: int,
    baseline_loss: float,
) -> None:
    """Atomically publish a resumable checkpoint without touching the active adapter."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = directory.with_name(directory.name + ".tmp")
    previous = directory.with_name(directory.name + ".previous")
    for path in (temporary,):
        if path.exists():
            shutil.rmtree(path)
    temporary.mkdir(parents=True)
    model.save_pretrained(temporary / "adapter", safe_serialization=True)
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
            "step": int(step),
            "baseline_loss": float(baseline_loss),
        },
        temporary / "optimizer.pt",
    )
    (temporary / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    # Keep one previous complete checkpoint so a crash during replacement is recoverable.
    if previous.exists():
        shutil.rmtree(previous)
    if directory.exists():
        directory.rename(previous)
    try:
        temporary.rename(directory)
    except BaseException:
        if previous.exists() and not directory.exists():
            previous.rename(directory)
        raise
    if previous.exists():
        shutil.rmtree(previous)


def load_checkpoint(directory: Path, *, expected_metadata: dict, optimizer: Any, torch: Any) -> dict:
    path = find_checkpoint(directory)
    if path is None:
        raise FileNotFoundError(f"No complete checkpoint found at {directory}")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if metadata != expected_metadata:
        raise ValueError(
            "Saved training checkpoint does not match this run's dataset/model/settings. "
            "It was preserved; change the run settings back or move the checkpoint aside."
        )
    state = torch.load(path / "optimizer.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    return {
        "step": int(state["step"]),
        "baseline_loss": float(state["baseline_loss"]),
        "adapter_path": str(path / "adapter"),
    }


def clear_checkpoint(directory: Path) -> None:
    for path in (
        directory,
        directory.with_name(directory.name + ".tmp"),
        directory.with_name(directory.name + ".previous"),
    ):
        if path.exists():
            shutil.rmtree(path)
