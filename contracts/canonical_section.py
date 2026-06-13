from dataclasses import dataclass
from contracts.enums import CorpusType, SectionType


# This is the cleaned legal structure object.
# One object = one meaningful legal unit after normalization.
@dataclass
class CanonicalSection:
    corpus: CorpusType          # Which corpus this belongs to
    section_type: SectionType   # part / chapter / article / clause
    section_id: str             # Stable id like "art_19"
    heading: str                # Human-readable title or heading
    text: str                   # Cleaned section text