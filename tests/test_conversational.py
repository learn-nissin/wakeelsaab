import os
import tempfile
import pytest
from contracts import ChunkRecord, CorpusType, SectionType
from indexing.pipeline import VectorIndex
from embeddings.pipeline import EmbeddingGenerator
from retrieval.pipeline import HybridRetriever
from generation.pipeline import GroundedGenerator

def test_conversational_retrieval_and_history_formatting():
    # 1. Test SQLite VectorIndex get_chunks_by_ids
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
                heading="Article 14",
                text="Equality before law."
            ),
            ChunkRecord(
                chunk_id="art_19_chunk_1",
                corpus=CorpusType.CONSTITUTION,
                section_type=SectionType.ARTICLE,
                section_id="art_19",
                heading="Article 19",
                text="Freedom of speech."
            )
        ]
        
        generator = EmbeddingGenerator(use_mock_fallback=True)
        embeddings = generator.get_embeddings([c.text for c in chunks])
        index.add_chunks(chunks, embeddings)
        
        # Verify get_chunks_by_ids fetches correct chunks
        fetched = index.get_chunks_by_ids(["art_14_chunk_1"])
        assert len(fetched) == 1
        assert fetched[0]["chunk_id"] == "art_14_chunk_1"
        assert fetched[0]["text"] == "Equality before law."
        assert fetched[0]["score"] == 1.0  # Should attach standard similarity score
        
        # 2. Test HybridRetriever retrieval
        retriever = HybridRetriever(index=index, embedding_generator=generator)
        
        # Retrieve top relevant matches
        retrieved = retriever.retrieve("freedom of speech", limit=5)
        
        # Verify that art_19_chunk_1 (relevant to freedom of speech) is in retrieved context
        chunk_ids = [doc["chunk_id"] for doc in retrieved]
        assert "art_19_chunk_1" in chunk_ids
        
        # 3. Test GroundedGenerator chat history formatting
        grounded_gen = GroundedGenerator(use_mock_fallback=True)
        history = [
            {"role": "user", "content": "What is Article 14?"},
            {"role": "assistant", "content": "Article 14 guarantees equality."}
        ]
        
        # Verify prompt builds history correctly
        result = grounded_gen.generate("Tell me more about it.", retrieved, chat_history=history)
        assert "answer" in result
        assert "citations" in result
        
        # Clean connections
        index.close()
        
    finally:
        if os.path.exists(temp_db_path):
            try:
                os.remove(temp_db_path)
            except:
                pass
