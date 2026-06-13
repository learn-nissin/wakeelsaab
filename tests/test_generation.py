from generation.pipeline import GroundedGenerator

def test_grounded_generator_empty_context():
    generator = GroundedGenerator(use_mock_fallback=True)
    result = generator.generate("What is Article 14?", [])
    assert "answer" in result
    assert "citations" in result
    assert len(result["citations"]) == 0
    assert "cannot answer" in result["answer"].lower() or "no legal sources" in result["answer"].lower()

def test_grounded_generator_with_context():
    generator = GroundedGenerator(use_mock_fallback=True)
    context_chunks = [
        {
            "chunk_id": "art_14_chunk_1",
            "heading": "Article 14: Equality before law",
            "text": "The State shall not deny to any person equality before the law."
        }
    ]
    result = generator.generate("What does Article 14 say?", context_chunks)
    assert "answer" in result
    assert "citations" in result
    assert len(result["citations"]) == 1
    assert result["citations"][0]["chunk_id"] == "art_14_chunk_1"
    assert result["citations"][0]["citation_key"] == "[1]"
    assert "Article 14" in result["citations"][0]["heading"]

def test_citation_extraction():
    generator = GroundedGenerator(use_mock_fallback=True)
    context_chunks = [
        {"chunk_id": "c1", "heading": "Article 14"},
        {"chunk_id": "c2", "heading": "Article 19"}
    ]
    text = "According to [1], equality is guaranteed. Also, [2] guarantees freedom."
    citations = generator._extract_citations_from_text(text, context_chunks)
    assert len(citations) == 2
    assert citations[0]["citation_key"] == "[1]"
    assert citations[0]["chunk_id"] == "c1"
    assert citations[1]["citation_key"] == "[2]"
    assert citations[1]["chunk_id"] == "c2"

    # Out of bounds citation should be ignored
    text_invalid = "This is out of bounds [3] and duplicate [1]."
    citations_invalid = generator._extract_citations_from_text(text_invalid, context_chunks)
    assert len(citations_invalid) == 1
    assert citations_invalid[0]["citation_key"] == "[1]"
