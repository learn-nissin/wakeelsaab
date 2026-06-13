from ingestion.pipeline import load_text_as_parsed_document


def test_load_text_as_parsed_document(tmp_path):
    sample = tmp_path / "coi.txt"
    sample.write_text("We, the people of India", encoding="utf-8")
    doc = load_text_as_parsed_document(str(sample), "Constitution")

    assert doc.title == "Constitution"
    assert doc.parser_name == "text_loader"
    assert "people of India" in doc.raw_text