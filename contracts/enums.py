from enum import StrEnum


# These are fixed string values used across the whole project.
# Using enums avoids random typos like "constution" vs "constitution".
class CorpusType(StrEnum):
    CONSTITUTION = "constitution"
    BNS = "bns"


# This tells us what level of legal structure a section belongs to.
# We start small now and can add SCHEDULE, APPENDIX, etc. later.
class SectionType(StrEnum):
    PART = "part"
    CHAPTER = "chapter"
    ARTICLE = "article"
    SECTION = "section"
    CLAUSE = "clause"