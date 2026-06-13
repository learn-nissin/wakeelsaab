import json
from contracts import ParsedDocument, CorpusType, SectionType
from normalization.pipeline import normalize_parsed_document


def test_normalize_parsed_document_returns_one_section():
    doc = ParsedDocument(
        source_path="data/raw/coi.txt",
        parser_name="text_loader",
        title="Constitution of India",
        raw_text="We, the people of India",
        page_count=0,
    )

    sections = normalize_parsed_document(doc)

    assert len(sections) == 1
    assert sections[0].heading == "Constitution of India"
    assert sections[0].text == "We, the people of India"


def test_normalize_bns_document():
    # Mock docling json batch elements for a BNS document
    elements = [
        {"text": "CHAPTER I", "label": "section_header", "page_no": 1},
        {"text": "PRELIMINARY", "label": "section_header", "page_no": 1},
        {"text": "Section 1. Short title, commencement and application.—(1) This Sanhita...", "label": "text", "page_no": 1},
        {"text": "CHAPTER II", "label": "section_header", "page_no": 5},
        {"text": "OF PUNISHMENTS", "label": "section_header", "page_no": 5},
        {"text": "Section 4. Punishments.—The punishments to which offenders...", "label": "text", "page_no": 5}
    ]
    
    doc = ParsedDocument(
        source_path="data/raw/BNS.pdf",
        parser_name="docling_batch_loader",
        title="Bharatiya Nyaya Sanhita",
        raw_text=json.dumps(elements),
        page_count=10,
    )
    
    # We cache _elements for the test to verify optimization too
    doc._elements = elements
    
    sections = normalize_parsed_document(doc)
    
    assert len(sections) == 2
    
    # Verify first section
    assert sections[0].corpus == CorpusType.BNS
    assert sections[0].section_type == SectionType.SECTION
    assert sections[0].section_id == "sec_1"
    assert sections[0].heading == "CHAPTER I: PRELIMINARY > Section 1: Short title, commencement and application"
    assert sections[0].text == "(1) This Sanhita..."
    
    # Verify second section
    assert sections[1].corpus == CorpusType.BNS
    assert sections[1].section_type == SectionType.SECTION
    assert sections[1].section_id == "sec_4"
    assert sections[1].heading == "CHAPTER II: OF PUNISHMENTS > Section 4: Punishments"
    assert sections[1].text == "The punishments to which offenders..."