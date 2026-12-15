from __future__ import annotations


class CharacterTokenizer:
    """Corpus-built Unicode character tokenizer with a stable unknown token."""

    UNK = "<unk>"

    def __init__(self, vocabulary: list[str] | None = None):
        if vocabulary is None:
            vocabulary = [self.UNK]
        if not vocabulary or vocabulary[0] != self.UNK:
            raise ValueError("Vocabulary must start with the <unk> token")
        if len(set(vocabulary)) != len(vocabulary):
            raise ValueError("Vocabulary contains duplicate tokens")
        self.vocabulary = list(vocabulary)
        self.token_to_id = {token: index for index, token in enumerate(self.vocabulary)}

    @classmethod
    def train(cls, text: str) -> "CharacterTokenizer":
        # Sorting makes checkpoints reproducible for identical corpora.
        return cls([cls.UNK, *sorted(set(text))])

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    def encode(self, text: str) -> list[int]:
        unknown = self.token_to_id[self.UNK]
        return [self.token_to_id.get(char, unknown) for char in text]

    def decode(self, tokens: list[int]) -> str:
        result = []
        for token in tokens:
            index = int(token)
            if 0 <= index < len(self.vocabulary):
                value = self.vocabulary[index]
                result.append("�" if value == self.UNK else value)
            else:
                result.append("�")
        return "".join(result)

    def to_dict(self) -> dict:
        return {"type": "character", "vocabulary": self.vocabulary}

    @classmethod
    def from_dict(cls, data: dict) -> "CharacterTokenizer":
        if data.get("type") != "character":
            raise ValueError("Unsupported tokenizer type")
        return cls(data["vocabulary"])
