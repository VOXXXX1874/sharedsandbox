"""Small public-data preview program executed through the normal pool lease."""


PREVIEW_CODE = '''from pathlib import Path
import json
import os
import pandas as pd

root = Path("data")
lines = ["Public input files:"]
csv_files = []
for parent, directories, files in os.walk(root):
    directories.sort()
    for name in sorted(files):
        path = Path(parent) / name
        lines.append(str(path.relative_to(root)))
        if path.suffix.lower() == ".csv":
            csv_files.append(path)
        if len(lines) >= 51:
            break
    if len(lines) >= 51:
        break
csv_files.sort(key=lambda path: ("train" not in path.stem.lower(), "test" not in path.stem.lower(), str(path)))
for path in csv_files[:5]:
    try:
        table = pd.read_csv(path, nrows=5)
        lines.append(json.dumps({"file": str(path.relative_to(root)), "columns": list(table.columns),
                                 "sample_rows": table.astype(str).apply(lambda column: column.str.slice(0, 300)).to_dict(orient="records")},
                                ensure_ascii=False))
    except Exception as error:
        lines.append(f"{path.name}: {type(error).__name__}: {error}")
preview = "\\n".join(lines)[:16000]
Path("data_preview.txt").write_text(preview)
print(preview, flush=True)
'''
