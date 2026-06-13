import json
import re
from contracts import CanonicalSection, CorpusType, ParsedDocument, SectionType


def clean_text(text: str) -> str:
    text = text.replace("\u0000", " ")
    # Replace multiple spaces/tabs within a single line with a single space
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    # Rejoin lines, skipping empty lines
    cleaned_text = "\n".join(line for line in lines if line)
    # Normalize multiple newlines to exactly \n\n for paragraph blocks
    cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text)
    return cleaned_text.strip()


def normalize_parsed_document(document: ParsedDocument) -> list[CanonicalSection]:
    # For plain text loader (e.g. backward compatibility in tests)
    if document.parser_name != "docling_batch_loader":
        # Check if BNS is specified in title or path
        title_lower = (document.title or "").lower()
        path_lower = (document.source_path or "").lower()
        is_bns = "bns" in title_lower or "bns" in path_lower or "bharatiya" in title_lower or "sanhita" in title_lower
        
        section = CanonicalSection(
            corpus=CorpusType.BNS if is_bns else CorpusType.CONSTITUTION,
            section_type=SectionType.SECTION if is_bns else SectionType.ARTICLE,
            section_id="doc_1",
            heading=document.title,
            text=document.raw_text.strip(),
        )
        return [section]

    # Load sequential parsed elements
    all_elements = getattr(document, "_elements", None)
    if all_elements is None:
        try:
            all_elements = json.loads(document.raw_text)
        except Exception:
            # Fallback if JSON decoding fails
            title_lower = (document.title or "").lower()
            path_lower = (document.source_path or "").lower()
            is_bns = "bns" in title_lower or "bns" in path_lower or "bharatiya" in title_lower or "sanhita" in title_lower
            
            return [CanonicalSection(
                corpus=CorpusType.BNS if is_bns else CorpusType.CONSTITUTION,
                section_type=SectionType.SECTION if is_bns else SectionType.ARTICLE,
                section_id="doc_1",
                heading=document.title,
                text=document.raw_text.strip(),
            )]

    # Determine corpus type (routing logic)
    title_lower = (document.title or "").lower()
    path_lower = (document.source_path or "").lower()
    if "bns" in title_lower or "bns" in path_lower or "bharatiya" in title_lower or "sanhita" in title_lower:
        return normalize_bns_document(all_elements)
    else:
        return normalize_coi_document(all_elements)


def normalize_coi_document(all_elements: list[dict]) -> list[CanonicalSection]:
    sections = []
    
    current_part = None
    current_chapter = None
    current_section_type = None
    current_section_id = None
    current_section_heading = ""
    current_section_text_parts = []
    
    in_preamble = False
    in_schedules = False
    
    part_re = re.compile(r"^\s*PART\s+([IVXLCDM]+)\s*$", re.IGNORECASE)
    chapter_re = re.compile(r"^\s*CHAPTER\s+([IVXLCDM]+)\s*$", re.IGNORECASE)
    article_re = re.compile(r"^\s*(\d+[A-Z]?)\.\s+(.*)$")
    schedule_re = re.compile(r"^\s*(FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH)\s+SCHEDULE\s*$", re.IGNORECASE)
    
    def save_current_section():
        nonlocal current_section_id, current_section_type, current_section_heading, current_section_text_parts
        if current_section_id and (current_section_text_parts or current_section_heading):
            text_content = clean_text("\n\n".join(current_section_text_parts))
            
            # Combine Part and Chapter heading prefixes for rich hierarchical context
            meta_prefix = ""
            if current_part:
                meta_prefix += f"{current_part} > "
            if current_chapter:
                meta_prefix += f"{current_chapter} > "
                
            heading_full = current_section_heading
            if meta_prefix:
                heading_full = f"{meta_prefix}{heading_full}"
                
            sections.append(
                CanonicalSection(
                    corpus=CorpusType.CONSTITUTION,
                    section_type=SectionType.ARTICLE if current_section_type != "schedule" else SectionType.CLAUSE,
                    section_id=current_section_id,
                    heading=heading_full,
                    text=text_content
                )
            )
        current_section_id = None
        current_section_type = None
        current_section_heading = ""
        current_section_text_parts = []
        
    preamble_started = False
    
    for idx, elem in enumerate(all_elements):
        text = elem["text"].strip()
        label = elem["label"]
        page_no = elem["page_no"]
        
        # Skip Table of Contents (pages 1 to 31)
        if page_no is not None and page_no < 32:
            continue
            
        # Automatically enter schedules mode on page 284+
        if page_no is not None and page_no >= 284:
            in_schedules = True
            
        # Filter out boilerplate
        if re.search(r"(?i)THE\s+CONSTITUTION\s+OF\s+INDIA", text) or re.search(r"(?i)^\(Part\s+[IVXLCDM]+", text):
            continue
            
        if not preamble_started:
            if text.upper() == "PREAMBLE" and label == "section_header":
                preamble_started = True
                in_preamble = True
                current_section_type = "preamble"
                current_section_id = "preamble"
                current_section_heading = "Preamble"
            continue
            
        # Check Part
        part_match = part_re.match(text)
        if part_match and label == "section_header":
            save_current_section()
            part_num = part_match.group(1)
            # Find next element for title
            part_title = ""
            for next_idx in range(idx + 1, min(idx + 5, len(all_elements))):
                next_elem = all_elements[next_idx]
                if next_elem["label"] == "section_header" and not part_re.match(next_elem["text"]):
                    part_title = next_elem["text"].strip()
                    break
            current_part = f"PART {part_num}: {part_title}"
            current_chapter = None  # Reset chapter when part changes
            in_preamble = False
            continue
            
        # Check Chapter
        chapter_match = chapter_re.match(text)
        if chapter_match and label == "section_header":
            save_current_section()
            chap_num = chapter_match.group(1)
            chap_title = ""
            for next_idx in range(idx + 1, min(idx + 5, len(all_elements))):
                next_elem = all_elements[next_idx]
                if next_elem["label"] == "section_header" and not chapter_re.match(next_elem["text"]):
                    chap_title = next_elem["text"].strip()
                    break
            current_chapter = f"CHAPTER {chap_num}: {chap_title}"
            continue
            
        # Check Schedule
        sched_match = schedule_re.match(text)
        if sched_match and label == "section_header":
            save_current_section()
            in_schedules = True
            sched_name = text
            sched_title = ""
            for next_idx in range(idx + 1, min(idx + 5, len(all_elements))):
                next_elem = all_elements[next_idx]
                if next_elem["label"] in ["section_header", "text"]:
                    sched_title = next_elem["text"].strip()
                    break
            current_section_type = "schedule"
            current_section_id = sched_name.lower().replace(" ", "_")
            current_section_heading = f"{sched_name}: {sched_title}"
            continue
            
        # Check Article (Only if we are not in schedules)
        if not in_schedules:
            if label == "footnote":
                continue
                
            is_footnote_text = (
                re.search(r"\b(?:Subs\.|Ins\.|Omitted|Added|Amended)\s+by\b", text) or
                re.search(r"\bw\.e\.f\.\b", text) or
                re.search(r"\bcoord_origin\b", text) or
                text.startswith("1. ") and ("Subs." in text or "Ins." in text)
            )
            if is_footnote_text:
                continue
                
            # Remove leading footnote references like "2 [21A. " or "2 [ 139A. " or simple leading " [139A. "
            norm_text = text
            norm_text = re.sub(r"^\s*\d+\s*\[\s*", "", norm_text)
            norm_text = re.sub(r"^\s*\[\s*", "", norm_text)
            
            art_match = article_re.match(norm_text)
            if art_match:
                save_current_section()
                art_num = art_match.group(1)
                rest = art_match.group(2).strip()
                
                # If original text started with a footnote bracket, strip trailing bracket if present
                if text != norm_text and rest.endswith("]"):
                    rest = rest[:-1].strip()
                
                divider_match = re.search(r"\.\s*(?:-+|—+|\()", rest)
                if divider_match:
                    split_idx = divider_match.start()
                    art_title = rest[:split_idx].strip()
                    art_text = rest[split_idx+1:].strip()
                else:
                    first_period = rest.find(".")
                    if first_period != -1 and first_period < 60:
                        art_title = rest[:first_period].strip()
                        art_text = rest[first_period+1:].strip()
                    else:
                        art_title = rest
                        art_text = ""
                        
                current_section_type = "article"
                current_section_id = f"art_{art_num.lower()}"
                current_section_heading = f"Article {art_num}: {art_title}"
                if art_text:
                    current_section_text_parts.append(art_text)
                continue
                
        # Accumulate text for active section
        if current_section_id:
            current_section_text_parts.append(text)
            
    save_current_section()
    return sections


def normalize_bns_document(all_elements: list[dict]) -> list[CanonicalSection]:
    sections = []
    
    current_chapter = None
    current_section_id = None
    current_section_heading = ""
    current_section_text_parts = []
    
    chapter_re = re.compile(r"^\s*CHAPTER\s+([IVXLCDM]+)\s*$", re.IGNORECASE)
    section_re = re.compile(r"^\s*Section\s+(\d+)\.?\s*(.*)$", re.IGNORECASE)
    section_num_re = re.compile(r"^\s*(\d+)\.\s+(.*)$")
    
    def save_current_section():
        nonlocal current_section_id, current_section_heading, current_section_text_parts
        if current_section_id and (current_section_text_parts or current_section_heading):
            text_content = clean_text("\n\n".join(current_section_text_parts))
            
            heading_full = current_section_heading
            if current_chapter:
                heading_full = f"{current_chapter} > {heading_full}"
                
            sections.append(
                CanonicalSection(
                    corpus=CorpusType.BNS,
                    section_type=SectionType.SECTION,
                    section_id=current_section_id,
                    heading=heading_full,
                    text=text_content
                )
            )
        current_section_id = None
        current_section_heading = ""
        current_section_text_parts = []

    for idx, elem in enumerate(all_elements):
        text = elem["text"].strip()
        label = elem["label"]
        
        # Filter out boilerplate
        if re.search(r"(?i)BHARATIYA\s+NYAYA\s+SANHITA", text):
            continue
            
        # Check Chapter
        chap_match = chapter_re.match(text)
        if chap_match and label == "section_header":
            save_current_section()
            chap_num = chap_match.group(1)
            # Find next element for title
            chap_title = ""
            for next_idx in range(idx + 1, min(idx + 5, len(all_elements))):
                next_elem = all_elements[next_idx]
                if next_elem["label"] == "section_header" and not chapter_re.match(next_elem["text"]):
                    chap_title = next_elem["text"].strip()
                    break
            current_chapter = f"CHAPTER {chap_num}: {chap_title}"
            continue

        # Check Section
        sec_match = section_re.match(text)
        if not sec_match and label == "section_header":
            # Check if it's formatted as "1. Title" under heading
            sec_match = section_num_re.match(text)
            
        if sec_match:
            save_current_section()
            sec_num = sec_match.group(1)
            rest = sec_match.group(2).strip()
            
            # Divide title from content
            divider_match = re.search(r"\.\s*(?:-+|—+|\()", rest)
            if divider_match:
                split_idx = divider_match.start()
                sec_title = rest[:split_idx].strip()
                sec_text = rest[split_idx+1:].strip()
                # Remove leading em-dash, dashes, periods, spaces, or replacement character equivalents
                sec_text = re.sub(r"^[—\-\s\.\u2014\ufffd]+", "", sec_text).strip()
            else:
                first_period = rest.find(".")
                if first_period != -1 and first_period < 60:
                    sec_title = rest[:first_period].strip()
                    sec_text = rest[first_period+1:].strip()
                    sec_text = re.sub(r"^[—\-\s\.\u2014\ufffd]+", "", sec_text).strip()
                else:
                    sec_title = rest
                    sec_text = ""
                    
            current_section_id = f"sec_{sec_num}"
            current_section_heading = f"Section {sec_num}: {sec_title}"
            if sec_text:
                current_section_text_parts.append(sec_text)
            continue
            
        # Accumulate text
        if current_section_id:
            current_section_text_parts.append(text)
            
    save_current_section()
    return sections