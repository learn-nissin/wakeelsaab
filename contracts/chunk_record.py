from dataclasses import dataclass
from contracts.enums import CorpusType, SectionType


# One retrievable unit stored later in the vector index.
# Metadata is kept simple now, but the shape is future-safe.
@dataclass
class ChunkRecord:
    chunk_id: str
    corpus: CorpusType
    section_type: SectionType
    section_id: str
    heading: str
    text: str