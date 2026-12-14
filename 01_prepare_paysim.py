import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile
from collections import Counter

project_dir = Path(__file__).parent
dataset_dir = project_dir / "dataset"

zip_path = next(dataset_dir.glob("*.zip"))

with ZipFile(zip_path, "r") as z:

    csv_name = next(
        name for name in z.namelist()
        if name.lower().endswith(".csv")
    )

    with z.open(csv_name) as file:

        reader = csv.DictReader(
            io.TextIOWrapper(file, encoding="utf-8")
        )

        step_counts = Counter()
        fraud_counts = Counter()
        type_counts = Counter()
        missing_counts = Counter()

        total = 0

        print("Analyzing PaySim dataset...")

        for row in reader:
            total += 1

            step = int(row["step"])
            fraud = int(row["isFraud"])

            step_counts[step] += 1
            fraud_counts[step] += fraud
            type_counts[row["type"]] += 1

            for col, value in row.items():
                if value is None or value.strip() == "":
                    missing_counts[col] += 1

        steps = sorted(step_counts)

        train_end = 0
        validation_end = 0
        cumulative = 0

        for step in steps:
            cumulative += step_counts[step]

            if cumulative >= total * 0.70:
                train_end = step
                break

        for step in steps:
            if step > train_end:
                cumulative += 0
                cumulative_val = sum(
                    step_counts[s] for s in steps
                    if s <= step
                )

                if cumulative_val >= total * 0.85:
                    validation_end = step
                    break

        def get_stats(start, end):
            rows = sum(
                step_counts[s]
                for s in steps if start <= s <= end
            )

            frauds = sum(
                fraud_counts[s]
                for s in steps if start <= s <= end
            )

            return {
                "start": start,
                "end": end,
                "transactions": rows,
                "fraud": frauds
            }

        result = {
            "total_transactions": total,
            "fraud_transactions": sum(fraud_counts.values()),
            "time_steps": [min(steps), max(steps)],
            "missing_values": dict(missing_counts),
            "transaction_types": dict(type_counts),
            "train": get_stats(min(steps), train_end),
            "validation": get_stats(train_end + 1, validation_end),
            "test": get_stats(validation_end + 1, max(steps))
        }

        output_path = dataset_dir / "paysim_split_config.json"

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4)

        print("\nDATASET SUMMARY")
        print(json.dumps(result, indent=4))

        print("\nConfiguration saved:", output_path)