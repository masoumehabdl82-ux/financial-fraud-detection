
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).parent
MODEL_DIR = BASE / "models"
FIG_DIR = MODEL_DIR / "figures"

FIG_DIR.mkdir(exist_ok=True)

result_path = MODEL_DIR / "delayed_final_test_results.json"

with open(result_path, "r") as f:
    data = json.load(f)

base = data["baseline"]
adaptive = data["adaptive"]



names = ["Precision", "Recall", "F1-score"]

x = np.arange(3)
width = 0.35

plt.figure(figsize=(9, 5))

plt.bar(
    x - width / 2,
    [base["precision"], base["recall"], base["f1"]],
    width,
    label="Baseline"
)

plt.bar(
    x + width / 2,
    [adaptive["precision"], adaptive["recall"], adaptive["f1"]],
    width,
    label="Delayed ADWIN"
)

plt.xticks(x, names)
plt.ylabel("Score")
plt.ylim(0, 1)
plt.title("Baseline vs Delayed ADWIN")
plt.legend()
plt.tight_layout()

plt.savefig(FIG_DIR / "delayed_performance.png", dpi=300)
plt.close()



for name, result in [
    ("baseline", base),
    ("adaptive", adaptive)
]:

    matrix = np.array([
        [result["TN"], result["FP"]],
        [result["FN"], result["TP"]]
    ])

    plt.figure(figsize=(7, 5))
    plt.imshow(matrix, cmap="Blues")

    plt.xticks([0, 1], ["Normal", "Fraud"])
    plt.yticks([0, 1], ["Normal", "Fraud"])

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {name}")

    for i in range(2):
        for j in range(2):
            plt.text(
                j, i,
                f"{matrix[i, j]:,}",
                ha="center",
                va="center",
                color="black"
            )

    plt.colorbar()
    plt.tight_layout()

    plt.savefig(
        FIG_DIR / f"delayed_confusion_{name}.png",
        dpi=300
    )

    plt.close()



plt.figure(figsize=(7, 5))

fpr_values = [
    base["FPR"] * 100,
    adaptive["FPR"] * 100
]

bars = plt.bar(
    ["Baseline", "Delayed ADWIN"],
    fpr_values
)

plt.ylabel("False Positive Rate (%)")
plt.title("False Positive Rate Comparison")

for bar, value in zip(bars, fpr_values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.4f}%",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    FIG_DIR / "delayed_fpr_comparison.png",
    dpi=300
)

plt.close()



steps = [data["evaluation_start_step"]]
thresholds = [data["initial_threshold"]]

for item in data["threshold_changes"]:
    steps.append(item["step"])
    thresholds.append(item["new"])

plt.figure(figsize=(10, 5))

plt.step(steps, thresholds, where="post")
plt.scatter(steps, thresholds)

plt.xlabel("Time Step")
plt.ylabel("Decision Threshold")
plt.title("Delayed ADWIN Threshold Adaptation")

plt.tight_layout()

plt.savefig(
    FIG_DIR / "delayed_threshold_changes.png",
    dpi=300
)

plt.close()


print("\nFINAL FIGURES CREATED")
print("Source:", result_path)
print("Output:", FIG_DIR)

for file in FIG_DIR.glob("delayed_*.png"):
    print(file.name)
