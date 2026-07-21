#!/usr/bin/env python3
"""
Concatenate all .py files under a directory (recursively) into a single
text file, with each entry formatted as:

    filepath: <relative path>
    filecode:
    <file content>

Usage:
    python condense.py [source_dir] [output_file]

Defaults:
    source_dir  = "."  (current directory)
    output_file = "condensed_py_code.txt"
"""

import sys
from pathlib import Path

# Directories to skip while walking the repo (edit as needed)
SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "env",
    "node_modules", ".tox", ".mypy_cache", ".pytest_cache",
    "build", "dist", ".idea", ".vscode",
}


def find_py_files(root: Path):
    """Recursively yield .py files under root, skipping noise directories."""
    for path in sorted(root.rglob("*.py")):
        if not any(part in SKIP_DIRS for part in path.parts):
            yield path


def condense(source_dir: str, output_file: str) -> None:
    root = Path(source_dir).resolve()
    out_path = Path(output_file)
    py_files = list(find_py_files(root))

    with out_path.open("w", encoding="utf-8") as out:
        for filepath in py_files:
            rel_path = filepath.relative_to(root)
            try:
                code = filepath.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                code = f"<< could not read file: {e} >>"

            out.write(f"filepath: {rel_path}\n")
            out.write(f"filecode:\n{code}\n")
            out.write("\n" + "-" * 80 + "\n\n")

    print(f"Condensed {len(py_files)} .py file(s) into '{out_path}'")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "."
    dst = sys.argv[2] if len(sys.argv) > 2 else "condensed_py_code.txt"
    condense(src, dst)