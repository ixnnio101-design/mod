from pathlib import Path

import torch

from nexus.config import ModelConfig
from nexus.model import NexusLM
from nexus.tokenizer import CharacterTokenizer


class NexusEngine:
    def __init__(self, path, device=None):
        self.path = Path(path)
        requested = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if requested == "cuda" and not torch.cuda.is_available():
            requested = "cpu"
        self.device = torch.device(requested)
        self.tokenizer = None
        self.model = None
        self.name = "not-loaded"
        if self.path.is_file():
            self.load()

    @property
    def ready(self):
        return self.model is not None

    def load(self):
        try:
            data = torch.load(self.path, map_location=self.device, weights_only=True)
        except TypeError:
            data = torch.load(self.path, map_location=self.device)

        config = ModelConfig.from_dict(data["config"])
        tokenizer = CharacterTokenizer.from_dict(data["tokenizer"])
        if tokenizer.vocab_size != config.vocab_size:
            raise ValueError("Checkpoint tokenizer size does not match model config")

        model = NexusLM(config).to(self.device)
        model.load_state_dict(data["model_state"])
        model.eval()
        self.tokenizer = tokenizer
        self.model = model
        self.name = data.get("model_name", "NEXUS experimental model")

    @torch.inference_mode()
    def reply(self, messages, max_new_tokens=160):
        if not self.ready:
            raise RuntimeError("No trained NEXUS checkpoint")

        prompt = "NEXUS conversation:\n"
        for message in messages[-8:]:
            role = "User" if message["role"] == "user" else "Assistant"
            prompt += f"{role}: {message['content']}\n"
        prompt += "Assistant:"

        ids = self.tokenizer.encode(prompt)
        ids = ids[-self.model.config.seq_len:]
        if not ids:
            ids = [0]
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        output = self.model.generate(input_ids, max_new_tokens=max_new_tokens)[0, len(ids):].tolist()
        answer = self.tokenizer.decode(output).split("\nUser:", 1)[0].strip()
        return answer or "Модель не сгенерировала текст. Попробуй изменить запрос или продолжить обучение."
