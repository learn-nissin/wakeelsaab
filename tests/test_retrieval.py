from contracts import ChunkRecord, CorpusType, SectionType
from embeddings.pipeline import EmbeddingGenerator
from indexing.pipeline import VectorIndex
from retrieval.pipeline import HybridRetriever
from reranking.pipeline import CrossEncoderReranker
import tempfile
import os

def test_hybrid_retrieval_and_reranking():
    fd, temp_db_path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    
    try:
        index = VectorIndex(db_path=temp_db_path)
        generator = EmbeddingGenerator()
        
        chunks = [
            ChunkRecord(
                chunk_id="art_14_chunk_1",
                corpus=CorpusType.CONSTITUTION,
                section_type=SectionType.ARTICLE,
                section_id="art_14",
                heading="Article 14: Equality before law",
                text="The State shall not deny to any person equality before the law."
            ),
            ChunkRecord(
                chunk_id="art_19_chunk_1",
                corpus=CorpusType.CONSTITUTION,
                section_type=SectionType.ARTICLE,
                section_id="art_19",
                heading="Article 19: Freedom of speech",
                text="All citizens shall have the right to freedom of speech and expression."
            )
        ]
        
        embeddings = generator.get_embeddings([c.text for c in chunks])
        index.add_chunks(chunks, embeddings)
        
        # Test HybridRetriever
        retriever = HybridRetriever(index=index, embedding_generator=generator)
        fused = retriever.retrieve("equality before law", limit=2)
        
        assert len(fused) == 2
        # Article 14 should rank first for "equality before law"
        assert fused[0]["chunk_id"] == "art_14_chunk_1"
        
        # Test Reranker
        reranker = CrossEncoderReranker()
        reranked = reranker.rerank("freedom of speech", fused)
        
        assert len(reranked) == 2
        # For "freedom of speech", Article 19 should be ranked first after reranking
        assert reranked[0]["chunk_id"] == "art_19_chunk_1"
        
        index.close()
    finally:
        try:
            index.close()
        except:
            pass
        if os.path.exists(temp_db_path):
            os.remove(temp_db_path)
