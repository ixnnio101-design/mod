from dataclasses import asdict, dataclass

@dataclass
class ModelConfig:
    vocab_size: int = 256
    dim: int = 128
    n_layers: int = 4
    n_heads: int = 4
    seq_len: int = 128
    dropout: float = 0.0

    def validate(self):
        if self.vocab_size != 256: raise ValueError("ByteTokenizer requires vocab_size=256")
        if min(self.dim, self.n_layers, self.n_heads) < 1 or self.seq_len < 2: raise ValueError("Invalid model dimensions")
        if self.dim % self.n_heads: raise ValueError("dim must be divisible by n_heads")
        if not 0 <= self.dropout < 1: raise ValueError("dropout must be in [0,1)")

    def to_dict(self): return asdict(self)

    @classmethod
    def from_dict(cls, data):
        obj = cls(**{k:v for k,v in data.items() if k in cls.__dataclass_fields__})
        obj.validate()
        return obj
