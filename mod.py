
from pathlib import Path

def condense_python_files(project_root="."):
    root = Path(project_root).resolve()
    output = root / "all_python_code.txt"

    folders = ["geomherd", "scripts", "tools", "tests", "experiments", "geomherd_ext"]
    py_files = []

    for folder in folders:
        folder_path = root / folder
        if folder_path.exists() and folder_path.is_dir():
            py_files.extend(
                p for p in folder_path.rglob("*.py")
                if "__pycache__" not in p.parts
            )

    py_files = sorted(set(py_files))

    with output.open("w", encoding="utf-8") as out:
        for file_path in py_files:
            relative_path = file_path.relative_to(root)

            out.write("=" * 100 + "\n")
            out.write(f"FILE PATH: {relative_path}\n")
            out.write("=" * 100 + "\n\n")

            try:
                out.write(file_path.read_text(encoding="utf-8"))
            except UnicodeDecodeError:
                out.write("[Skipped: file is not valid UTF-8]\n")

            out.write("\n\n")

    print(f"Collected {len(py_files)} Python files.")
    print(f"Output: {output}")


if __name__ == "__main__":
    condense_python_files(".")
