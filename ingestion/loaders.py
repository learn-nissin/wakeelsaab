from pathlib import Path


# Reads a text file from disk and returns its full contents.
# We keep this tiny on purpose so it is easy to test and debug.
def read_text_file(file_path: str) -> str:
    path = Path(file_path)

    # Explicit UTF-8 is safer than relying on Windows defaults.
    return path.read_text(encoding="utf-8")