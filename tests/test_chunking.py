from contracts import CanonicalSection, CorpusType, SectionType
from chunking.pipeline import chunk_sections


def test_chunk_sections_returns_chunk_records():
    sections = [
        CanonicalSection(
            corpus=CorpusType.CONSTITUTION,
            section_type=SectionType.ARTICLE,
            section_id="art_14",
            heading="Article 14",
            text="Equality before law",
        )
    ]

    chunks = chunk_sections(sections)

    assert len(chunks) == 1
    assert chunks[0].chunk_id == "art_14_chunk_1"
    assert chunks[0].text == "Article 14. Text: Equality before law"


def test_paragraph_sliding_window_chunking():
    # Construct a section with multiple distinct paragraphs
    # Paragraph 1: 8 words
    # Paragraph 2: 8 words
    # Paragraph 3: 8 words
    # Paragraph 4: 8 words
    paragraphs = [
        "This is paragraph one of this legal section.",
        "Here is paragraph two of this legal section.",
        "Then we have paragraph three of this section.",
        "Finally here is paragraph four of the section."
    ]
    
    sections = [
        CanonicalSection(
            corpus=CorpusType.CONSTITUTION,
            section_type=SectionType.ARTICLE,
            section_id="art_21",
            heading="Article 21",
            text="\n\n".join(paragraphs),
        )
    ]
    
    # We pass target size 15 words to force splitting across paragraphs
    # Let's adjust chunking.pipeline target size parameter if we want,
    # or we can test with a real-sized section of 400 words.
    # Let's write paragraphs that exceed 300 words to test splitting naturally.
    long_paras = [
        "Word " * 120, # Paragraph 1: 120 words
        "Test " * 120, # Paragraph 2: 120 words
        "Paragraph " * 120, # Paragraph 3: 120 words
        "Last " * 50 # Paragraph 4: 50 words
    ]
    
    sections[0].text = "\n\n".join(long_paras)
    chunks = chunk_sections(sections)
    
    # Since Paragraph 1 (120) + Paragraph 2 (120) = 240 words (fits within 300 words target limit)
    # Paragraph 3 (120 words) would exceed 300 words if added to chunk 1 (240 + 120 = 360 > 300).
    # So Chunk 1 will contain Paragraph 1 + Paragraph 2.
    # Chunk 2 will start with overlap. With 2 paragraphs in Chunk 1, overlap count is max(1, round(2 * 0.15)) = 1.
    # So Chunk 2 starts from Paragraph 2 (index 1).
    # Chunk 2 contains Paragraph 2 (120) + Paragraph 3 (120) = 240 words.
    # Chunk 3 starts from Paragraph 3 (index 2) and contains Paragraph 3 (120) + Paragraph 4 (50) = 170 words.
    
    assert len(chunks) > 1
    assert chunks[0].chunk_id == "art_21_chunk_1_split_1"
    assert chunks[1].chunk_id == "art_21_chunk_1_split_2"
    assert "Word" in chunks[0].text
    assert "Test" in chunks[0].text
    assert "Test" in chunks[1].text  # Verifies overlap


def test_word_sliding_window_fallback():
    # Long flat text with no paragraph breaks
    flat_text = "Word " * 400
    
    sections = [
        CanonicalSection(
            corpus=CorpusType.CONSTITUTION,
            section_type=SectionType.ARTICLE,
            section_id="art_19",
            heading="Article 19",
            text=flat_text,
        )
    ]
    
    chunks = chunk_sections(sections)
    
    assert len(chunks) > 1
    assert "split_1" in chunks[0].chunk_id
    assert "split_2" in chunks[1].chunk_id