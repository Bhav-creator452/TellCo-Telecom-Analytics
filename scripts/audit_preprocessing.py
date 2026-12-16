
import json
from pathlib import Path

notebook_path = Path(
    "notebooks/day_03_data_preprocessing.ipynb"
)

with open(notebook_path, encoding="utf-8") as file:
    notebook = json.load(file)

keywords = [
    "fillna",
    "SimpleImputer",
    "mean",
    "median",
    "mode",
    "outlier",
    "iqr",
    "quantile",
    "clip",
    "replace",
    "isnull",
    "isna"
]

print("=" * 75)
print("PREPROCESSING NOTEBOOK AUDIT")
print("=" * 75)

for index, cell in enumerate(notebook["cells"]):

    if cell["cell_type"] != "code":
        continue

    source = "".join(cell.get("source", []))
    source_lower = source.lower()

    matches = [
        keyword
        for keyword in keywords
        if keyword.lower() in source_lower
    ]

    if matches:
        print(f"\n{'=' * 75}")
        print(f"CELL {index}")
        print("Matched keywords:", matches)
        print("-" * 75)
        print(source)

print("\nAudit completed.")
