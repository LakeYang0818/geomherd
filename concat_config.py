"""
Concatenates all .md, .yaml/.yml, and .json files found anywhere under the
'experiments' folder (including nested subfolders) into a single output file,
experiments_config.txt, with each entry showing the file's path followed by
its content.
"""

from pathlib import Path

# ---- Configuration ----
SOURCE_DIR = "experiments"
OUTPUT_FILE = "experiments_config.txt"
EXTENSIONS = {".md", ".yaml", ".yml", ".json"}


def concatenate_files(source_dir: str, output_file: str, extensions: set) -> None:
    source_path = Path(source_dir)

    if not source_path.exists():
        print(f"Error: folder '{source_dir}' not found.")
        return

    # Recursively find matching files in all nested subfolders, sorted for
    # stable, repeatable output order.
    files = sorted(
        p for p in source_path.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )

    if not files:
        print(f"No matching files found under '{source_dir}'.")
        return

    with open(output_file, "w", encoding="utf-8") as out:
        for file_path in files:
            try:
                content = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                content = f"[Could not read file as UTF-8 text: {file_path}]"

            out.write(f"File path: {file_path}\n")
            out.write("-" * 60 + "\n")
            out.write(content.rstrip("\n"))
            out.write("\n\n" + "=" * 60 + "\n\n")

    print(f"Done. Concatenated {len(files)} file(s) into '{output_file}'.")


if __name__ == "__main__":
    concatenate_files(SOURCE_DIR, OUTPUT_FILE, EXTENSIONS)