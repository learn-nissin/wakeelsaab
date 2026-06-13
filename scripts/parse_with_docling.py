from __future__ import annotations

import argparse
import json
from pathlib import Path

from docling.document_converter import DocumentConverter


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse a document with Docling.")
    parser.add_argument("input_file", help="Path to input PDF/document")
    parser.add_argument(
        "--outdir",
        default="data/processed",
        help="Directory for output files (default: data/processed)",
    )
    parser.add_argument(
        "--stem",
        default=None,
        help="Optional base filename for outputs (default: input filename stem)",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Also export markdown alongside JSON",
    )
    args = parser.parse_args()

    input_path = Path(args.input_file).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    stem = args.stem or input_path.stem

    converter = DocumentConverter()
    result = converter.convert(str(input_path))
    doc = result.document

    json_path = outdir / f"{stem}.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(doc.export_to_dict(), f, ensure_ascii=False, indent=2)

    print(f"JSON written to: {json_path}")

    if args.markdown:
        md_path = outdir / f"{stem}.md"
        md_path.write_text(doc.export_to_markdown(), encoding="utf-8")
        print(f"Markdown written to: {md_path}")


if __name__ == "__main__":
    main()