from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "data" / "runs"
CHECKPOINT = ROOT / "data" / "checkpoints" / "nexus.pt"
_lock = threading.Lock()
_process: subprocess.Popen | None = None
_log_path: Path | None = None


def start_training(steps: int = 3000, ram_limit_gb: float = 10.0) -> dict:
    global _process, _log_path
    with _lock:
        if _process is not None and _process.poll() is None:
            raise RuntimeError("Обучение уже запущено.")
        corpus = ROOT / "data" / "corpus"
        if not any(corpus.rglob("*.txt")):
            raise RuntimeError("В data/corpus нет .txt файлов. Добавь учебные материалы в UTF-8.")
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        log_file = RUN_DIR / "latest-training.log"
        handle = log_file.open("w", encoding="utf-8")
        args = [
            sys.executable, str(ROOT / "scripts" / "train.py"),
            "--data", str(corpus),
            "--out", str(CHECKPOINT),
            "--steps", str(steps),
            "--batch-size", "1",
            "--seq-len", "256",
            "--ram-limit-gb", str(ram_limit_gb),
        ]
        if CHECKPOINT.is_file():
            args.append("--resume")
        try:
            _process = subprocess.Popen(
                args, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        finally:
            handle.close()
        _log_path = log_file
        return {"started": True, "pid": _process.pid, "resume": "--resume" in args}


def training_status() -> dict:
    with _lock:
        process = _process
        log_path = _log_path
    running = process is not None and process.poll() is None
    log = ""
    if log_path and log_path.exists():
        log = log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
    steps = re.findall(r"step (\d+)/(\d+)", log)
    latest = steps[-1] if steps else None
    losses = re.findall(r"train=([0-9.]+) validation=([0-9.]+)", log)
    last_loss = losses[-1] if losses else None
    return {
        "running": running,
        "pid": process.pid if process else None,
        "return_code": process.poll() if process and not running else None,
        "step": int(latest[0]) if latest else 0,
        "total_steps": int(latest[1]) if latest else 0,
        "train_loss": float(last_loss[0]) if last_loss else None,
        "validation_loss": float(last_loss[1]) if last_loss else None,
        "log": log,
    }


def stop_training() -> dict:
    with _lock:
        process = _process
    if process is None or process.poll() is not None:
        return {"stopped": False, "reason": "Обучение не запущено."}
    process.terminate()
    return {"stopped": True, "message": "Остановка отправлена. Последний сохранённый лучший checkpoint останется на диске."}
