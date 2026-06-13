from indexing.pipeline import VectorIndex
from embeddings.pipeline import EmbeddingGenerator

class HybridRetriever:
    def __init__(self, index: VectorIndex, embedding_generator: EmbeddingGenerator):
        self.index = index
        self.embedding_generator = embedding_generator

    def retrieve(self, query: str, limit: int = 5, rrf_k: int = 60) -> list[dict]:
        # Generate query embedding
        query_vector = self.embedding_generator.get_embedding(query)
        
        # We search a broader candidate set (e.g. 3x the final limit) to allow fusion
        search_limit = max(limit * 3, 20)
        
        # 1. Lexical search (BM25)
        bm25_results = self.index.search_bm25(query, limit=search_limit)
        
        # 2. Semantic search (Vectors)
        vector_results = self.index.search_vector(query_vector, limit=search_limit)
        
        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores = {}
        doc_details = {}
        
        # Merge BM25 ranks
        for rank, doc in enumerate(bm25_results, start=1):
            chunk_id = doc["chunk_id"]
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + (1.0 / (rrf_k + rank))
            doc_details[chunk_id] = doc
            
        # Merge Vector ranks
        for rank, doc in enumerate(vector_results, start=1):
            chunk_id = doc["chunk_id"]
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + (1.0 / (rrf_k + rank))
            # If we don't have it from BM25, store it
            if chunk_id not in doc_details:
                doc_details[chunk_id] = doc
                
        # Sort candidates by combined RRF score descending
        sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        
        # Build final candidates list
        fused_results = []
        for cid in sorted_ids[:limit]:
            doc = doc_details[cid]
            # Attach RRF fusion score
            fused_results.append({
                "chunk_id": doc["chunk_id"],
                "corpus": doc["corpus"],
                "section_type": doc["section_type"],
                "section_id": doc["section_id"],
                "heading": doc["heading"],
                "text": doc["text"],
                "score": rrf_scores[cid]
            })
            
        return fused_results
