from dataclasses import dataclass


# This is the raw parser-level object.
# It represents one parsed file before we clean or normalize it.
@dataclass
class ParsedDocument:
    source_path: str          # Original file path, like data/raw/coi.pdf
    parser_name: str          # Which parser created this, e.g. docling or marker
    title: str                # Document title if available
    raw_text: str             # Full extracted text from the parser
    page_count: int           # Total pages seen by the parser