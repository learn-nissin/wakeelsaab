from contracts import CanonicalSection, ChunkRecord


def split_text_by_words(text: str, target_size: int = 275, overlap_percent: float = 0.15) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    overlap_size = int(target_size * overlap_percent)
    step = target_size - overlap_size
    if step <= 0:
        step = 1
        
    i = 0
    while i < len(words):
        chunk_words = words[i : i + target_size]
        chunks.append(" ".join(chunk_words))
        if i + target_size >= len(words):
            break
        i += step
    return chunks


def chunk_sections(sections: list[CanonicalSection]) -> list[ChunkRecord]:
    chunks = []

    for index, section in enumerate(sections, start=1):
        paragraphs = [p.strip() for p in section.text.split("\n\n") if p.strip()]
        
        # Determine whether to use paragraph-level splitting or word-level fallback
        use_paragraph_split = len(paragraphs) > 1 and all(len(p.split()) <= 350 for p in paragraphs)
        
        chunk_texts = []
        
        if use_paragraph_split:
            i = 0
            while i < len(paragraphs):
                current_chunk_paras = []
                current_word_count = 0
                
                j = i
                while j < len(paragraphs):
                    p_word_len = len(paragraphs[j].split())
                    
                    if not current_chunk_paras:
                        current_chunk_paras.append(paragraphs[j])
                        current_word_count += p_word_len
                        j += 1
                    else:
                        # Keep chunk size around 250-300 words
                        if current_word_count + p_word_len <= 300:
                            current_chunk_paras.append(paragraphs[j])
                            current_word_count += p_word_len
                            j += 1
                        else:
                            break
                            
                chunk_texts.append("\n\n".join(current_chunk_paras))
                
                if j >= len(paragraphs):
                    break
                
                # 10-20% paragraph overlap (target 15%)
                num_paras_in_chunk = len(current_chunk_paras)
                overlap_count = int(round(num_paras_in_chunk * 0.15))
                overlap_count = max(1, overlap_count)
                overlap_count = min(num_paras_in_chunk - 1, overlap_count)
                
                i = j - overlap_count
        else:
            # Fallback to word-level sliding window
            chunk_texts = split_text_by_words(section.text, target_size=275, overlap_percent=0.15)
            
        # If the text was empty, default to at least one chunk to avoid losing sections
        if not chunk_texts:
            chunk_texts = [section.text]
            
        # Create ChunkRecords with dynamic chunk_ids
        num_chunks = len(chunk_texts)
        for split_idx, chunk_text in enumerate(chunk_texts, start=1):
            # Form chunk_id: section_id_chunk_index if only 1 chunk, or section_id_chunk_index_split_split_index
            if num_chunks == 1:
                chunk_id = f"{section.section_id}_chunk_{index}"
            else:
                chunk_id = f"{section.section_id}_chunk_{index}_split_{split_idx}"
                
            # Prepend hierarchical heading for context-rich embeddings
            enriched_text = f"{section.heading}. Text: {chunk_text}"
            
            chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    corpus=section.corpus,
                    section_type=section.section_type,
                    section_id=section.section_id,
                    heading=section.heading,
                    text=enriched_text,
                )
            )

    return chunks