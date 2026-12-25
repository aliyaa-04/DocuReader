
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def retrieve_chunks(
    question: str,
    model: SentenceTransformer,
    index: faiss.IndexFlatIP,
    chunks: list[dict],
    top_k: int = 3,
    min_score: float = 0.5

) -> list[dict]:
    """
    Retrieve the most semantically relevant chunks
    for a user's question.
    """

    if not question.strip():
        return []

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if index.ntotal != len(chunks):
        raise ValueError("Index and chunk count mismatch")

    if index.ntotal == 0:
        return []

    # Generate the question embedding

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.ascontiguousarray(
        query_embedding,
        dtype=np.float32
    )

    # Search the FAISS index

    top_k = min(top_k, index.ntotal)

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    # Map vector positions back to original chunks

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        if score < min_score:
            continue

        chunk = chunks[idx]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "page_number": chunk["page_number"],
            "text": chunk["text"],
            "score": float(score)
            
        })

    return results
