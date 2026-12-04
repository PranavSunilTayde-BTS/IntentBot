import json
from pathlib import Path

import faiss

from rag.chunking import chunk_text
from rag.embeddings import generate_embeddings, EMBEDDING_DIMENSION


BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
FAISS_STORE_DIR = BASE_DIR / "faiss_store"


def ingest_documents():

    documents = []

    # Read knowledge-base files
    for file_path in KNOWLEDGE_BASE_DIR.glob("*"):

        if file_path.suffix.lower() not in [".md", ".txt"]:
            continue

        content = file_path.read_text(encoding="utf-8")

        chunks = chunk_text(content)

        for chunk in chunks:
            documents.append({
                "text": chunk,
                "source": file_path.name
            })

    if not documents:
        raise ValueError("No documents found in knowledge_base")

    print(f"Total chunks: {len(documents)}")

    # Generate embeddings
    texts = [doc["text"] for doc in documents]

    vectors = generate_embeddings(texts)

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(vectors)

    # Create FAISS index
    index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)

    index.add(vectors)

    # Create storage directory
    FAISS_STORE_DIR.mkdir(parents=True, exist_ok=True)

    # Save FAISS index
    faiss.write_index(
        index,
        str(FAISS_STORE_DIR / "loan.index")
    )

    # Save corresponding text metadata
    with open(
        FAISS_STORE_DIR / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(documents, file, indent=4, ensure_ascii=False)

    print("FAISS ingestion completed!")
    print(f"Total vectors stored: {index.ntotal}")
    print(f"Vector dimensions: {index.d}")


if __name__ == "__main__":
    ingest_documents()