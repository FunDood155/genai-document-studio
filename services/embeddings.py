"""Run Chroma's MiniLM ONNX model locally with explicit token bounds."""
from functools import cached_property
from math import isfinite
from pathlib import Path

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from filelock import FileLock
from tokenizers import Tokenizer

from services.chunking import MAX_TOKENS

MODEL = "all-MiniLM-L6-v2"
DIMENSION = 384
BATCH_SIZE = 32
CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "model_cache" / MODEL


class EmbeddingError(RuntimeError):
    pass


def validate_vectors(vectors, expected):
    if len(vectors) != expected or any(
        len(vector) != DIMENSION or not all(isfinite(value) for value in vector)
        or not any(value != 0 for value in vector)
        for vector in vectors
    ):
        raise EmbeddingError("The embedding runtime returned invalid vectors.")
    return [[float(value) for value in vector] for vector in vectors]


class LocalEmbeddings:
    def __init__(self, cache=CACHE_DIR):
        self.cache = Path(cache)
        self.engine = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
        self.engine.DOWNLOAD_PATH = self.cache

    @cached_property
    def tokenizer(self):
        try:
            self.cache.mkdir(parents=True, exist_ok=True)
            with FileLock(self.cache / ".download.lock", timeout=120):
                self.engine(["Initialize document embeddings."])
                tokenizer = Tokenizer.from_file(str(self.cache / "onnx" / "tokenizer.json"))
            tokenizer.no_truncation()
            tokenizer.no_padding()
            return tokenizer
        except Exception as error:
            raise EmbeddingError(
                "Could not load MiniLM. Check the first-run internet connection, cache permissions, and disk space, then retry."
            ) from error

    def embed(self, texts):
        tokenizer = self.tokenizer
        if any(len(encoding.ids) > MAX_TOKENS for encoding in tokenizer.encode_batch(texts)):
            raise EmbeddingError("The text exceeds MiniLM’s 256-token limit. Shorten the question and retry.")
        vectors = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            try:
                vectors.extend(validate_vectors(self.engine(batch), len(batch)))
            except Exception as error:
                raise EmbeddingError("MiniLM could not generate valid local embeddings.") from error
        return vectors


def main():
    encoder = LocalEmbeddings()
    vectors = encoder.embed([
        "Where can I borrow a bicycle?",
        "Which place lends bikes?",
        "The telescope measures distant stars.",
    ])
    dot = lambda left, right: sum(a * b for a, b in zip(left, right))
    print(f"{MODEL}: {len(vectors[0])} dimensions, first five values {vectors[0][:5]}")
    print(f"Related cosine similarity: {dot(vectors[0], vectors[1]):.4f}")
    print(f"Unrelated cosine similarity: {dot(vectors[0], vectors[2]):.4f}")


if __name__ == "__main__":
    main()
