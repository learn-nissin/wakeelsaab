from __future__ import annotations

import json
import re
from pathlib import Path

from pypdf import PdfReader
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker import HierarchicalChunker

try:
    from docling.backend.docling_parse_backend import DoclingParseDocumentBackend
except Exception:
    DoclingParseDocumentBackend = None


def ask_path(prompt: str) -> Path:
    while True:
        value = input(prompt).strip().strip('"')
        path = Path(value).expanduser().resolve()

        if path.is_file() and path.suffix.lower() == ".pdf":
            return path

        if path.is_dir():
            pdfs = sorted(path.glob("*.pdf"))
            if not pdfs:
                print("That folder has no PDF files. Try again.")
                continue

            print("\nPDF files found:")
            for i, pdf in enumerate(pdfs, start=1):
                print(f"{i}. {pdf.name}")

            while True:
                choice = input("Choose PDF number: ").strip()
                try:
                    idx = int(choice)
                    if 1 <= idx <= len(pdfs):
                        return pdfs[idx - 1]
                except ValueError:
                    pass
                print("Invalid choice. Try again.")

        print("Invalid PDF file path. Enter a PDF file or a folder containing PDFs.")


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    suffix = " [Y/n]: " if default else " [y/N]: "
    while True:
        value = input(prompt + suffix).strip().lower()
        if value == "":
            return default
        if value in {"y", "yes"}:
            return True
        if value in {"n", "no"}:
            return False
        print("Please enter y or n.")


def ask_positive_int(prompt: str, default: int | None = None) -> int:
    while True:
        raw = input(prompt).strip()
        if raw == "" and default is not None:
            return default
        try:
            n = int(raw)
            if n >= 1:
                return n
        except ValueError:
            pass
        print("Enter a valid positive integer.")


def sanitize_text(text: str) -> str:
    text = text.replace("\u0000", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_converter(disable_tables: bool) -> DocumentConverter:
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False
    pipeline_options.do_table_structure = not disable_tables

    pdf_option_kwargs = {"pipeline_options": pipeline_options}
    if DoclingParseDocumentBackend is not None:
        pdf_option_kwargs["backend"] = DoclingParseDocumentBackend

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(**pdf_option_kwargs)
        }
    )


def chunk_to_dict(chunk, idx: int) -> dict:
    data = {
        "chunk_id": idx,
        "text": sanitize_text(getattr(chunk, "text", "") or ""),
    }

    if hasattr(chunk, "path"):
        data["path"] = chunk.path
    if hasattr(chunk, "page"):
        data["page"] = chunk.page
    if hasattr(chunk, "bbox"):
        data["bbox"] = chunk.bbox
    if hasattr(chunk, "meta") and chunk.meta is not None:
        try:
            data["meta"] = chunk.meta.model_dump()
        except Exception:
            try:
                data["meta"] = dict(chunk.meta)
            except Exception:
                data["meta"] = str(chunk.meta)

    return data


def main() -> None:
    print("\n=== Docling Full PDF Batch Parser ===\n")

    pdf_path = ask_path("Enter PDF file path or folder path: ")
    batch_size = ask_positive_int("Enter pages per batch [default 10]: ", default=10)
    export_markdown = ask_yes_no("Also export Markdown per batch?", default=True)
    disable_tables = ask_yes_no(
        "Disable table structure parsing for lower memory use?",
        default=False,
    )

    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)

    outdir = pdf_path.parent / "processed"
    outdir.mkdir(parents=True, exist_ok=True)

    base_name = pdf_path.stem
    batch_dir = outdir / f"{base_name}_batches"
    batch_dir.mkdir(parents=True, exist_ok=True)

    converter = build_converter(disable_tables=disable_tables)

    full_output = {
        "source_file": str(pdf_path),
        "total_pages": total_pages,
        "batch_size": batch_size,
        "ocr_enabled": False,
        "table_structure_enabled": not disable_tables,
        "batches": [],
    }

    current = 1
    batch_no = 1

    while current <= total_pages:
        end_page = min(current + batch_size - 1, total_pages)
        print(f"\n[{batch_no}] Parsing pages {current}-{end_page} ...")

        result = converter.convert(str(pdf_path), page_range=(current, end_page))
        doc = result.document

        chunker = HierarchicalChunker()
        semantic_chunks = [chunk_to_dict(c, i + 1) for i, c in enumerate(chunker.chunk(doc))]

        batch_record = {
            "batch_number": batch_no,
            "page_range": {"start": current, "end": end_page},
            "docling_output": doc.export_to_dict(),
            "semantic_chunk_count": len(semantic_chunks),
            "semantic_chunks": semantic_chunks,
        }

        batch_json_path = batch_dir / f"{base_name}_p{current:03d}-{end_page:03d}.semantic.json"
        with batch_json_path.open("w", encoding="utf-8") as f:
            json.dump(batch_record, f, ensure_ascii=False, indent=2)

        if export_markdown:
            batch_md_path = batch_dir / f"{base_name}_p{current:03d}-{end_page:03d}.md"
            batch_md_path.write_text(doc.export_to_markdown(), encoding="utf-8")

        full_output["batches"].append({
            "batch_number": batch_no,
            "page_range": {"start": current, "end": end_page},
            "semantic_json_file": str(batch_json_path),
            "semantic_chunk_count": len(semantic_chunks),
        })

        print(f"[{batch_no}] Done. Chunks: {len(semantic_chunks)}")

        current = end_page + 1
        batch_no += 1

    full_json_path = outdir / f"{base_name}.full_parse_manifest.json"
    with full_json_path.open("w", encoding="utf-8") as f:
        json.dump(full_output, f, ensure_ascii=False, indent=2)

    print("\nAll batches completed.")
    print(f"Manifest: {full_json_path}")
    print(f"Batch folder: {batch_dir}")


if __name__ == "__main__":
    main()