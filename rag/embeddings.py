import hashlib
import re
import numpy as np

EMBEDDING_DIMENSION = 768


def tokenize(text: str) -> list[str]:
    """Convert text into normalized tokens."""

    return re.findall(r"\w+", text.lower())


def generate_embeddings(
    texts: list[str],
    dimensions: int = EMBEDDING_DIMENSION
) -> np.ndarray:

    embeddings = np.zeros(
        (len(texts), dimensions),
        dtype="float32"
    )

    for row, text in enumerate(texts):

        for token in tokenize(text):

            digest = hashlib.blake2b(
                token.encode("utf-8"),
                digest_size=8
            ).digest()

            column = int.from_bytes(
                digest, "little"
            ) % dimensions

            embeddings[row, column] += 1.0

        norm = np.linalg.norm(embeddings[row])

        if norm:
            embeddings[row] /= norm

    return embeddings


def generate_embedding(text: str) -> np.ndarray:

    return generate_embeddings([text])[0]