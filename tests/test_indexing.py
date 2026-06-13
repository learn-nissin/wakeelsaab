from contracts import ChunkRecord, CorpusType, SectionType
from embeddings.pipeline import EmbeddingGenerator
from indexing.pipeline import VectorIndex
import tempfile
import os

def test_embedding_generator_mock_fallback():
    # Test deterministic mock fallback generator
    generator = EmbeddingGenerator(use_mock_fallback=True)
    
    vec1 = generator.get_embedding("Article 14: Equality before law")
    vec2 = generator.get_embedding("Article 14: Equality before law")
    vec3 = generator.get_embedding("Article 19: Freedom of speech")
    
    assert len(vec1) == 768
    assert vec1 == vec2  # Must be deterministic
    assert vec1 != vec3  # Different inputs should yield different vectors

def test_vector_index_operations():
    # Use temporary file for test db
    fd, temp_db_path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    
    try:
        index = VectorIndex(db_path=temp_db_path)
        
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
        
        generator = EmbeddingGenerator()
        embeddings = generator.get_embeddings([c.text for c in chunks])
        
        # Test addition
        index.add_chunks(chunks, embeddings)
        
        # Test vector search
        q_vec = generator.get_embedding("equality before the law")
        results = index.search_vector(q_vec, limit=5)
        
        assert len(results) == 2
        assert results[0]["chunk_id"] == "art_14_chunk_1"
        assert results[0]["score"] > results[1]["score"]
        
        # Test BM25 search
        bm25_results = index.search_bm25("freedom speech", limit=5)
        assert len(bm25_results) >= 1
        assert bm25_results[0]["chunk_id"] == "art_19_chunk_1"
        
        index.close()
    finally:
        try:
            index.close()
        except:
            pass
        if os.path.exists(temp_db_path):
            os.remove(temp_db_path)
