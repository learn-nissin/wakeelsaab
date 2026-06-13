from ingestion.loaders import read_text_file


def test_read_text_file(tmp_path):
    sample = tmp_path / "sample.txt"
    sample.write_text("Hello Constitution", encoding="utf-8")
    assert read_text_file(str(sample)) == "Hello Constitution"