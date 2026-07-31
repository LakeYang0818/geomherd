from pathlib import Path

folder = Path("/Users/lakeyang/Desktop/lake_projects/geom-herd-traders-1/")

output_file = "file_list.txt"

with open(output_file, "w", encoding="utf-8") as f:
    for file in folder.rglob("*"):
        if '.git/' not in file.as_posix() and '.venv/' not in file.as_posix():
            if file.is_file():
                f.write(f"{file.relative_to(folder)}\n")

print(f"Saved to {output_file}")