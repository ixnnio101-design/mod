from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 512
    dim: int = 64
    n_layers: int = 2
    n_heads: int = 4
    seq_len: int = 256
    dropout: float = 0.0

    def validate(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if min(self.dim, self.n_layers, self.n_heads) < 1:
            raise ValueError("Model dimensions must be positive")
        if self.seq_len < 2:
            raise ValueError("seq_len must be at least 2")
        if self.dim % self.n_heads:
            raise ValueError("dim must be divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        obj = cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        obj.validate()
        return obj
