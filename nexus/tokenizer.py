class ByteTokenizer:
    """Transparent UTF-8 byte tokenizer. Every token is one byte (0..255)."""
    vocab_size = 256
    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8", errors="replace"))
    def decode(self, tokens: list[int]) -> str:
        return bytes(max(0, min(255, int(x))) for x in tokens).decode("utf-8", errors="replace")
