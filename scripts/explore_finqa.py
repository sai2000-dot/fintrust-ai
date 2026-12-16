import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "finqa" / "train.json"

with DATA_PATH.open("r", encoding="utf-8") as file:
    dataset = json.load(file)

print("FinTrust AI - Dataset Exploration")
print("-" * 50)

print("Dataset path:", DATA_PATH)
print("Dataset type:", type(dataset))
print("Total records:", len(dataset))

first_record = dataset[0]

print("First record type:", type(first_record))
print("First record keys:", list(first_record.keys()))

print("\n" + "=" * 60)
print("FIRST FINANCIAL RECORD")
print("=" * 60)

print("\nRecord ID:")
print(first_record["id"])

print("\nSource filename:")
print(first_record["filename"])

print("\nQuestion and Answer fields:")

qa = first_record["qa"]

print(list(qa.keys()))

print("\nQuestion and Answer contents:")

print(json.dumps(qa, indent=4, ensure_ascii=False))