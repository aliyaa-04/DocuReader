
import faiss
import numpy as np


def create_index(
    embeddings: np.ndarray
) -> faiss.IndexFlatIP:
    """
    Create a FAISS index using normalized embeddings
    and inner-product similarity.
    """

    embeddings = np.ascontiguousarray(
        embeddings, dtype=np.float32
    )

    if embeddings.ndim != 2 or len(embeddings) == 0:
        raise ValueError("Expected a non-empty embedding matrix")

    dimensions = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimensions)

    index.add(embeddings)

    return index
