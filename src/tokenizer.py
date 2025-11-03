class ByteTokenizer:
    def __init__(self): self.vocab_size = 256
    def encode(self, text: str): return list(text.encode("utf-8", errors="ignore"))
    def decode(self, ids): return bytes(ids).decode("utf-8", errors="ignore")

