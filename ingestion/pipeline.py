from contracts import ParsedDocument
from ingestion.loaders import read_text_file
import json
import re
from pathlib import Path
from docling_core.types.doc import DoclingDocument


# Builds a minimal ParsedDocument from a text file.
# For now, parser_name is manual because we are not using Docling/Marker yet.
def load_text_as_parsed_document(file_path: str, title: str) -> ParsedDocument:
    text = read_text_file(file_path)
    return ParsedDocument(
        source_path=file_path,
        parser_name="text_loader",
        title=title,
        raw_text=text,
        page_count=0,
    )


# Reads the pre-processed Docling JSON batch files sequentially and packages them into a ParsedDocument.
def load_docling_json_batches_as_parsed_document(json_dir: str, title: str) -> ParsedDocument:
    dir_path = Path(json_dir)
    # Find coi.p*.docling.json or any *.docling.json, sort them by page start range
    json_files = sorted(
        list(dir_path.glob("*.docling.json")),
        key=lambda p: int(re.search(r"p(\d+)-", p.name).group(1)) if re.search(r"p(\d+)-", p.name) else 0
    )
    
    if not json_files:
        raise FileNotFoundError(f"No docling.json batch files found in directory: {json_dir}")

    all_elements = []
    total_pages = 0

    for f in json_files:
        doc = DoclingDocument.load_from_json(f)
        total_pages += doc.num_pages()
        for item, level in doc.iterate_items():
            page_no = None
            if item.prov:
                page_no = item.prov[0].page_no
                
            label_str = str(item.label).lower()
            if "table" in label_str:
                try:
                    text = item.export_to_markdown(doc=doc)
                except Exception:
                    try:
                        text = item.export_to_markdown()
                    except Exception:
                        text = ""
                all_elements.append({
                    "text": text,
                    "label": "table",
                    "page_no": page_no
                })
            elif hasattr(item, "text") and item.text:
                all_elements.append({
                    "text": item.text,
                    "label": getattr(item.label, "value", str(item.label)),
                    "page_no": page_no
                })

    doc = ParsedDocument(
        source_path=str(dir_path),
        parser_name="docling_batch_loader",
        title=title,
        raw_text=json.dumps(all_elements),
        page_count=total_pages
    )
    doc._elements = all_elements
    return doc