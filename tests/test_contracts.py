from contracts import CanonicalSection, CorpusType, ParsedDocument, SectionType


def test_contract_objects_can_be_created():
    parsed = ParsedDocument("a.pdf", "docling", "COI", "text", 395)
    section = CanonicalSection(CorpusType.CONSTITUTION, SectionType.ARTICLE, "art_14", "Article 14", "Equality")
    assert parsed.page_count == 395
    assert section.section_id == "art_14"