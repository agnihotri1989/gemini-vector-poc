import math
from gemini_vector_poc.embedder import get_embedding, EMBEDDING_DIM
from gemini_vector_poc.schemas import DocumentChunk, SearchFilter, SearchResult

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Do vectors ke beech ka angle/similarity score (-1 se 1 ke beech) nikaalta hai."""
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)

class MetadataVectorIndex:
    def __init__(self) -> None:
        self._chunks: list[DocumentChunk] = []

    def add_document(self, chunk: DocumentChunk) -> None:
        """Document ko Gemini se embed karke index mein store karta hai."""
        chunk.embedding = get_embedding(chunk.text, task_type="RETRIEVAL_DOCUMENT")
        self._chunks.append(chunk)

    def _matches_filter(self, chunk: DocumentChunk, flt: SearchFilter | None) -> bool:
        """Strict Metadata Gatekeeper (Pre-Filtering)."""
        if flt is None:
            return True
        if flt.department and chunk.metadata.department != flt.department:
            return False
        if flt.year and chunk.metadata.year != flt.year:
            return False
        if flt.access_level and chunk.metadata.access_level != flt.access_level:
            return False
        return True

    def search(
        self,
        query: str,
        top_k: int = 2,
        flt: SearchFilter | None = None,
    ) -> list[SearchResult]:
        # Step 1: PRE-FILTERING -> Sirf allowed metadata wale docs rakho
        candidates = [c for c in self._chunks if self._matches_filter(c, flt)]
        if not candidates:
            return []

        # Step 2: Query ko RETRIEVAL_QUERY vector mein badlo
        query_vec = get_embedding(query, task_type="RETRIEVAL_QUERY")

        # Step 3: Sirf filtered candidates par Cosine Similarity chalao
        scored = [
            SearchResult(
                doc_id=chunk.doc_id,
                score=round(cosine_similarity(query_vec, chunk.embedding), 4),
                text=chunk.text,
                metadata=chunk.metadata,
            )
            for chunk in candidates
        ]
        # yahan score ke basis per sort ho rha hain aur reverse=True ka matlab descending order mein matlab highest score pehle aayega
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]
