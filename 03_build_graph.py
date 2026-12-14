
import csv
import gzip
import hashlib
import json
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "dataset" / "processed"
OUTPUT_DIR = DATA_DIR / "graph"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TYPE_MAP = {
    "PAYMENT": 0,
    "TRANSFER": 1,
    "CASH_OUT": 2,
    "DEBIT": 3,
    "CASH_IN": 4
}

FIELDS = [
    "step",
    "src",
    "dst",
    "amount",
    "type_id",
    "oldbalanceOrg",
    "oldbalanceDest",
    "label"
]


def get_node_id(name):
    digest = hashlib.blake2b(
        name.encode("utf-8"),
        digest_size=8
    ).digest()

    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def build_graph(split):

    input_file = DATA_DIR / f"{split}.csv.gz"
    output_file = OUTPUT_DIR / f"{split}_edges.csv.gz"

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    count = 0

    print(f"\nBuilding {split} graph...")

    with gzip.open(
        input_file, "rt", encoding="utf-8", newline=""
    ) as source:

        reader = csv.DictReader(source)

        with gzip.open(
            output_file, "wt", encoding="utf-8",
            newline=""
        ) as target:

            writer = csv.writer(target)
            writer.writerow(FIELDS)

            for row in reader:

                src = get_node_id(row["nameOrig"])
                dst = get_node_id(row["nameDest"])

                type_id = TYPE_MAP[row["type"]]

                writer.writerow([
                    int(row["step"]),
                    src,
                    dst,
                    row["amount"],
                    type_id,
                    row["oldbalanceOrg"],
                    row["oldbalanceDest"],
                    int(row["isFraud"])
                ])

                count += 1

                if count % 500000 == 0:
                    print(f"Processed: {count:,}")

    print(f"{split} edges created: {count:,}")

    return count


results = {}

for split in ["train", "validation", "test"]:
    results[split] = build_graph(split)


metadata = {
    "node_definition": "Financial account",
    "edge_definition": "Directed financial transaction",
    "node_id_method": "Blake2b 63-bit hash",
    "transaction_types": TYPE_MAP,
    "edge_features": FIELDS,
    "edge_counts": results
}

metadata_file = OUTPUT_DIR / "graph_info.json"

with open(metadata_file, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print("\nGRAPH CONSTRUCTION COMPLETED")
print("Output directory:", OUTPUT_DIR)
print("Total edges:", sum(results.values()))
