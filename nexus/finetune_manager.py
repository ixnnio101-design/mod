from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "finetuning"
DATASET = DATA_DIR / "approved.jsonl"
RUN_DIR = ROOT / "data" / "runs"
ADAPTER_DIR = ROOT / "models" / "qwen3-lora"
PREVIOUS_ADAPTER_DIR = ADAPTER_DIR.with_name(ADAPTER_DIR.name + ".previous")
_lock = threading.Lock()
_dataset_lock = threading.RLock()
_process: subprocess.Popen | None = None
_log_path: Path | None = None


def add_example(prompt: str, answer: str) -> dict:
    prompt, answer = prompt.strip(), answer.strip()
    if len(prompt) < 3 or len(answer) < 2:
        raise ValueError("Запрос и эталонный ответ слишком короткие.")
    if len(prompt) > 8000 or len(answer) > 12000:
        raise ValueError("Пример слишком длинный.")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    key = (prompt.casefold(), answer.casefold())
    with _dataset_lock:
        if DATASET.exists():
            with DATASET.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        item = json.loads(line)
                    except (json.JSONDecodeError, AttributeError):
                        continue
                    if (str(item.get("prompt", "")).casefold(), str(item.get("answer", "")).casefold()) == key:
                        return {"added": False, "reason": "duplicate", **stats()}
        with DATASET.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"prompt": prompt, "answer": answer}, ensure_ascii=False) + "\n")
            handle.flush()
    return {"added": True, **stats()}


def stats() -> dict:
    count = 0
    with _dataset_lock:
        if DATASET.exists():
            with DATASET.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(item, dict) and item.get("prompt") and item.get("answer"):
                        count += 1
    try:
        dataset_display = str(DATASET.relative_to(ROOT))
    except ValueError:
        dataset_display = str(DATASET)
    return {
        "examples": count,
        "minimum_examples": 50,
        "adapter_exists": (ADAPTER_DIR / "adapter_config.json").is_file(),
        "previous_adapter_exists": (PREVIOUS_ADAPTER_DIR / "adapter_config.json").is_file(),
        "dataset_path": dataset_display,
    }


def start_finetuning(steps: int = 100, ram_limit_gb: float = 9.0) -> dict:
    global _process, _log_path
    with _lock:
        if _process is not None and _process.poll() is None:
            raise RuntimeError("Дообучение уже запущено.")
        info = stats()
        if info["examples"] < info["minimum_examples"]:
            raise RuntimeError(
                f"Нужно минимум {info['minimum_examples']} проверенных примеров; сейчас: {info['examples']}."
            )
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        log_file = RUN_DIR / "latest-lora-training.log"
        # Freeze the exact dataset used by this run. Later approvals must not
        # mutate the input while the trainer is reading it.
        snapshot = RUN_DIR / f"approved-{time.time_ns()}.jsonl"
        with _dataset_lock:
            snapshot.write_bytes(DATASET.read_bytes())
        checkpoint_dir = RUN_DIR / "lora-checkpoint"
        checkpoint_available = (
            (checkpoint_dir / "metadata.json").is_file()
            or (checkpoint_dir.with_name(checkpoint_dir.name + ".previous") / "metadata.json").is_file()
        )
        args = [
            sys.executable, str(ROOT / "scripts" / "finetune_qwen.py"),
            "--dataset", str(snapshot),
            "--adapter-out", str(ADAPTER_DIR),
            "--checkpoint-dir", str(checkpoint_dir),
            "--steps", str(steps),
            "--ram-limit-gb", str(ram_limit_gb),
        ]
        handle = log_file.open("w", encoding="utf-8")
        env = None
        try:
            import os
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["TOKENIZERS_PARALLELISM"] = "false"
            _process = subprocess.Popen(
                args, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
                text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        finally:
            handle.close()
        _log_path = log_file
        return {
            "started": True, "pid": _process.pid, "mode": "CPU LoRA",
            "resuming_from_checkpoint": checkpoint_available, **info
        }


def status() -> dict:
    with _lock:
        process, log_path = _process, _log_path
    running = process is not None and process.poll() is None
    log = log_path.read_text(encoding="utf-8", errors="replace")[-14000:] if log_path and log_path.exists() else ""
    return {
        "running": running,
        "pid": process.pid if process else None,
        "return_code": process.poll() if process and not running else None,
        "log": log,
        "checkpoint_available": (
            (RUN_DIR / "lora-checkpoint" / "metadata.json").is_file()
            or (RUN_DIR / "lora-checkpoint.previous" / "metadata.json").is_file()
        ),
        **stats(),
    }


def stop() -> dict:
    with _lock:
        process = _process
    if process is None or process.poll() is not None:
        return {"stopped": False, "reason": "Дообучение не запущено."}
    process.terminate()
    return {"stopped": True, "message": "Остановка отправлена. Текущий рабочий адаптер не заменяется до успешной проверки качества."}



def rollback_adapter() -> dict:
    """Swap the accepted adapter with the last accepted version."""
    with _lock:
        if _process is not None and _process.poll() is None:
            raise RuntimeError("Нельзя откатить адаптер во время дообучения.")
        if not (PREVIOUS_ADAPTER_DIR / "adapter_config.json").is_file():
            raise RuntimeError("Сохранённой предыдущей версии адаптера нет.")
        if not (ADAPTER_DIR / "adapter_config.json").is_file():
            raise RuntimeError("Текущий адаптер не найден.")
        temporary = ADAPTER_DIR.with_name(ADAPTER_DIR.name + ".rollback-temp")
        if temporary.exists():
            import shutil
            shutil.rmtree(temporary)
        ADAPTER_DIR.rename(temporary)
        try:
            PREVIOUS_ADAPTER_DIR.rename(ADAPTER_DIR)
            temporary.rename(PREVIOUS_ADAPTER_DIR)
        except BaseException:
            if ADAPTER_DIR.exists() and not PREVIOUS_ADAPTER_DIR.exists():
                ADAPTER_DIR.rename(PREVIOUS_ADAPTER_DIR)
            if temporary.exists() and not ADAPTER_DIR.exists():
                temporary.rename(ADAPTER_DIR)
            raise
        return {
            "rolled_back": True,
            "message": "Предыдущая версия стала активной на диске. Перезапусти NEXUS, чтобы модель загрузила её в память.",
            **stats(),
        }
