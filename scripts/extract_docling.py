from __future__ import annotations

import argparse
import json
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption


def build_converter(do_ocr: bool = False, artifacts_path: str | None = None) -> DocumentConverter:
    pipeline_options = PdfPipelineOptions(do_ocr=do_ocr)
    if artifacts_path:
        pipeline_options.artifacts_path = artifacts_path

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def convert_file(
    input_path: Path,
    output_dir: Path,
    as_json: bool = True,
    as_markdown: bool = True,
    do_ocr: bool = False,
    artifacts_path: str | None = None,
    page_range: tuple[int, int] | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    converter = build_converter(do_ocr=do_ocr, artifacts_path=artifacts_path)
    if page_range is None:
        result = converter.convert(str(input_path))
    else:
        result = converter.convert(str(input_path), page_range=page_range)
    document = result.document

    outputs = {"input": str(input_path)}
    stem = input_path.stem

    if page_range:
        stem = f"{stem}.p{page_range[0]}-{page_range[1]}"

    if as_markdown:
        md_path = output_dir / f"{stem}.md"
        md_path.write_text(document.export_to_markdown(), encoding="utf-8")
        outputs["markdown"] = str(md_path)

    if as_json:
        json_path = output_dir / f"{stem}.docling.json"
        json_path.write_text(
            json.dumps(document.export_to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        outputs["json"] = str(json_path)

    return outputs


def parse_page_range(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    start_str, end_str = value.split("-")
    return (int(start_str), int(end_str))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract a document with Docling to Markdown and JSON.")
    parser.add_argument("input", help="Path to the input document, e.g. data/raw/coi.pdf")
    parser.add_argument("-o", "--output-dir", default="data/processed", help="Output directory")
    parser.add_argument("--markdown-only", action="store_true", help="Write only Markdown output")
    parser.add_argument("--json-only", action="store_true", help="Write only JSON output")
    parser.add_argument("--ocr", action="store_true", help="Enable OCR for scanned PDFs")
    parser.add_argument("--artifacts-path", help="Local Docling model directory")
    parser.add_argument("--page-range", help="Page range like 1-10")

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if not input_path.exists():
        raise SystemExit(f"Input file not found: {input_path}")

    as_markdown = not args.json_only
    as_json = not args.markdown_only
    page_range = parse_page_range(args.page_range)

    outputs = convert_file(
        input_path=input_path,
        output_dir=output_dir,
        as_json=as_json,
        as_markdown=as_markdown,
        do_ocr=args.ocr,
        artifacts_path=args.artifacts_path,
        page_range=page_range,
    )
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()