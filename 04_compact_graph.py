
import csv
import gzip
import json
import pickle
from pathlib import Path

BASE = Path(__file__).parent
GRAPH_DIR = BASE / "dataset" / "processed" / "graph"

node_map = {}
next_id = 0

columns = [
    "step", "src", "dst", "amount",
    "type_id", "oldbalanceOrg",
    "oldbalanceDest", "label"
]

for split in ["train", "validation", "test"]:

    source = GRAPH_DIR / f"{split}_edges.csv.gz"
    target = GRAPH_DIR / f"{split}_compact.csv.gz"

    print(f"\nProcessing {split}...")

    count = 0

    with gzip.open(source, "rt", newline="") as src:
        reader = csv.DictReader(src)

        with gzip.open(target, "wt", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=columns)
            writer.writeheader()

            for row in reader:

                for key in ["src", "dst"]:
                    old_id = int(row[key])

                    if old_id not in node_map:
                        node_map[old_id] = next_id
                        next_id += 1

                    row[key] = node_map[old_id]

                writer.writerow(row)
                count += 1

                if count % 500000 == 0:
                    print(f"Processed: {count:,}")

    print(f"{split} completed: {count:,}")


with open(GRAPH_DIR / "node_map.pkl", "wb") as f:
    pickle.dump(node_map, f, protocol=pickle.HIGHEST_PROTOCOL)


metadata = {
    "total_nodes": next_id,
    "total_edges": sum(
        4463587 if s == "train"
        else 980416 if s == "validation"
        else 918617
        for s in ["train", "validation", "test"]
    )
}

with open(GRAPH_DIR / "compact_info.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\nCOMPACT GRAPH COMPLETED")
print("Total nodes:", next_id)
print("Total edges:", metadata["total_edges"])
