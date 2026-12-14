from pathlib import Path
from zipfile import ZipFile
import csv
import io
import gzip


BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = DATASET_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


zip_files = list(DATASET_DIR.glob("*.zip"))

if not zip_files:
    raise FileNotFoundError("PaySim ZIP file not found!")

ZIP_PATH = zip_files[0]


TRAIN_END = 323
VALID_END = 378


COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isFraud"
]


files = {
    "train": gzip.open(
        OUTPUT_DIR / "train.csv.gz", "wt",
        encoding="utf-8", newline=""
    ),
    "validation": gzip.open(
        OUTPUT_DIR / "validation.csv.gz", "wt",
        encoding="utf-8", newline=""
    ),
    "test": gzip.open(
        OUTPUT_DIR / "test.csv.gz", "wt",
        encoding="utf-8", newline=""
    )
}

writers = {}

for name, file in files.items():
    writers[name] = csv.writer(file)
    writers[name].writerow(COLUMNS)

counts = {
    name: {"rows": 0, "fraud": 0}
    for name in files
}

try:
    with ZipFile(ZIP_PATH, "r") as z:

        csv_name = next(
            name for name in z.namelist()
            if name.lower().endswith(".csv")
        )

        with z.open(csv_name) as raw:
            text = io.TextIOWrapper(
                raw, encoding="utf-8", newline=""
            )

            reader = csv.DictReader(text)

            for row in reader:

                step = int(row["step"])
                fraud = int(row["isFraud"])

                if step <= TRAIN_END:
                    split = "train"

                elif step <= VALID_END:
                    split = "validation"

                else:
                    split = "test"

                writers[split].writerow(
                    [row[col] for col in COLUMNS]
                )

                counts[split]["rows"] += 1
                counts[split]["fraud"] += fraud

                total = sum(
                    item["rows"] for item in counts.values()
                )

                if total % 1_000_000 == 0:
                    print(f"Processed: {total:,}")

finally:
    for file in files.values():
        file.close()

print("\nFINAL SPLIT RESULTS")

for name, values in counts.items():
    print(
        f"{name}: "
        f"{values['rows']:,} transactions | "
        f"{values['fraud']:,} fraud"
    )

print("\nFiles saved in:", OUTPUT_DIR)
print("PROCESS COMPLETED")