from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "finetuning"
DATASET = DATA_DIR / "approved.jsonl"
RUN_DIR = ROOT / "data" / "runs"
ADAPTER_DIR = ROOT / "models" / "qwen3-lora"
_lock = threading.Lock()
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
    if DATASET.exists():
        for line in DATASET.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (item.get("prompt", "").casefold(), item.get("answer", "").casefold()) == key:
                return {"added": False, "reason": "duplicate", **stats()}
    with DATASET.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"prompt": prompt, "answer": answer}, ensure_ascii=False) + "\n")
    return {"added": True, **stats()}


def stats() -> dict:
    count = 0
    if DATASET.exists():
        with DATASET.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                    if item.get("prompt") and item.get("answer"):
                        count += 1
                except json.JSONDecodeError:
                    pass
    try:
        dataset_display = str(DATASET.relative_to(ROOT))
    except ValueError:
        dataset_display = str(DATASET)
    return {
        "examples": count,
        "minimum_examples": 30,
        "adapter_exists": (ADAPTER_DIR / "adapter_config.json").is_file(),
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
        handle = log_file.open("w", encoding="utf-8")
        args = [
            sys.executable, str(ROOT / "scripts" / "finetune_qwen.py"),
            "--dataset", str(DATASET),
            "--adapter-out", str(ADAPTER_DIR),
            "--steps", str(steps),
            "--ram-limit-gb", str(ram_limit_gb),
        ]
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
        return {"started": True, "pid": _process.pid, "mode": "CPU LoRA", **info}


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
        **stats(),
    }


def stop() -> dict:
    with _lock:
        process = _process
    if process is None or process.poll() is not None:
        return {"stopped": False, "reason": "Дообучение не запущено."}
    process.terminate()
    return {"stopped": True, "message": "Остановка отправлена. Текущий рабочий адаптер не заменяется до успешной проверки качества."}
