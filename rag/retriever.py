import json
from pathlib import Path

import faiss

from rag.embeddings import generate_embedding


BASE_DIR = Path(__file__).resolve().parent
FAISS_STORE_DIR = BASE_DIR / "faiss_store"


def retrieve_context(query: str, top_k: int = 3):

    index_path = FAISS_STORE_DIR / "loan.index"
    metadata_path = FAISS_STORE_DIR / "metadata.json"

    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "FAISS index not found. Run ingestion first."
        )

    # Load FAISS index
    index = faiss.read_index(str(index_path))

    # Load metadata
    with open(metadata_path, "r", encoding="utf-8") as file:
        documents = json.load(file)

    if index.ntotal == 0:
        return []

    # Generate query embedding
    query_vector = generate_embedding(query).reshape(1, -1)

    # Normalize query vector
    faiss.normalize_L2(query_vector)

    # Search FAISS
    k = min(top_k, index.ntotal)

    scores, indices = index.search(query_vector, k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "text": documents[idx]["text"],
            "source": documents[idx]["source"],
            "score": float(score)
        })

    return results


if __name__ == "__main__":

    query = "What documents are required for a personal loan?"

    results = retrieve_context(query)

    for result in results:
        print("\nScore:", result["score"])
        print("Source:", result["source"])
        print("Text:", result["text"])