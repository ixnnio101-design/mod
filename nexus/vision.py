from __future__ import annotations

import os
import threading
from io import BytesIO

_lock = threading.RLock()
_processor = None
_model = None


def status() -> dict:
    configured = bool(os.getenv("NEXUS_VISION_MODEL", "").strip())
    return {
        "configured": configured,
        "model": os.getenv("NEXUS_VISION_MODEL", "").strip() or None,
        "loaded": _model is not None,
        "backend": "CPU" if configured else None,
        "note": "Optional vision model; it is separate from the compact chat model.",
    }


def answer_image(data: bytes, question: str) -> dict:
    model_name = os.getenv("NEXUS_VISION_MODEL", "").strip()
    if not model_name:
        raise RuntimeError(
            "Vision model is not configured. Set NEXUS_VISION_MODEL to a compatible BLIP VQA model, "
            "for example Salesforce/blip-vqa-base, then restart NEXUS."
        )
    if not data or len(data) > 8 * 1024 * 1024:
        raise ValueError("Изображение пустое или превышает 8 МБ.")
    if not question.strip() or len(question) > 500:
        raise ValueError("Вопрос к изображению должен содержать 1–500 символов.")

    try:
        from PIL import Image
        image = Image.open(BytesIO(data))
        if image.width * image.height > 20_000_000:
            raise ValueError("Разрешение изображения превышает 20 мегапикселей.")
        image = image.convert("RGB")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Файл не является корректным изображением.") from exc

    global _processor, _model
    with _lock:
        if _model is None:
            try:
                import torch
                from transformers import BlipForQuestionAnswering, BlipProcessor
                torch.set_num_threads(min(2, os.cpu_count() or 2))
                _processor = BlipProcessor.from_pretrained(model_name)
                _model = BlipForQuestionAnswering.from_pretrained(model_name)
                _model.to("cpu")
                _model.eval()
            except Exception as exc:
                _processor, _model = None, None
                raise RuntimeError(f"Не удалось загрузить vision-модель {model_name}: {exc}") from exc
        import torch
        inputs = _processor(images=image, text=question.strip(), return_tensors="pt")
        with torch.inference_mode():
            output = _model.generate(**inputs, max_new_tokens=64)
        answer = _processor.decode(output[0], skip_special_tokens=True).strip()
    return {"answer": answer, "model": model_name, "backend": "CPU"}
