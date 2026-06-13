from pathlib import Path
import subprocess


raw_dir = Path("data/raw")
pdf_files = list(raw_dir.glob("*.pdf"))

if not pdf_files:
    raise FileNotFoundError("No PDF found in data/raw")

subprocess.run(
    ["marker_single", str(pdf_files[0]), "--output_dir", "data/parsed", "--output_format", "json"],
    check=True,
)