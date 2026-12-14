
import csv
import gzip
import json
from pathlib import Path
from collections import deque

import numpy as np
from river.drift import ADWIN


BASE = Path(__file__).parent
MODEL_DIR = BASE / "models"
GRAPH = BASE / "dataset" / "processed" / "graph"

DELAY_STEPS = 24
DELTA = 0.002
WINDOW_SIZE = 5000
MIN_NORMALS = 1000
COOLDOWN_NORMALS = 1000



data = np.load(MODEL_DIR / "validation_scores.npz")

scores = data["scores"]
labels = data["labels"].astype(np.int8)


# Recover chronological timestamps
steps = []
csv_labels = []

with gzip.open(
    GRAPH / "validation_compact.csv.gz",
    "rt", newline="", encoding="utf-8"
) as f:

    reader = csv.DictReader(f)

    for row in reader:
        steps.append(int(row["step"]))
        csv_labels.append(int(row["label"]))

steps = np.asarray(steps, dtype=np.int32)
csv_labels = np.asarray(csv_labels, dtype=np.int8)

if len(steps) != len(scores):
    raise ValueError("Prediction and dataset lengths do not match.")

if not np.array_equal(labels, csv_labels):
    raise ValueError("Validation labels are not aligned.")



unique_steps = np.unique(steps)

n_cal = int(len(unique_steps) * 0.4)
cutoff = unique_steps[n_cal]

cal_mask = steps < cutoff
stream_mask = steps >= cutoff

cal_scores = scores[cal_mask]
cal_labels = labels[cal_mask]

stream_scores = scores[stream_mask]
stream_labels = labels[stream_mask]
stream_steps = steps[stream_mask]


def metrics(pred, y):

    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)

    f1 = (
        2 * precision * recall /
        max(precision + recall, 1e-12)
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "FPR": fpr,
        "TP": tp,
        "FP": fp,
        "FN": fn
    }


def find_threshold(s, y):

    candidates = np.unique(
        np.quantile(s, np.linspace(0.001, 0.999, 200))
    )

    best_f1 = -1
    best_t = 0.5

    for t in candidates:

        result = metrics(s >= t, y)

        if result["f1"] > best_f1:
            best_f1 = result["f1"]
            best_t = float(t)

    return best_t



initial_threshold = find_threshold(
    cal_scores, cal_labels
)

normal_calibration = cal_scores[cal_labels == 0]

target_fpr = float(
    np.mean(normal_calibration >= initial_threshold)
)

print("Calibration steps:",
      int(unique_steps[0]), "-", int(unique_steps[n_cal - 1]))

print("Evaluation steps:",
      int(unique_steps[n_cal]), "-", int(unique_steps[-1]))

print("Label delay:", DELAY_STEPS, "hours")
print("Initial threshold:", initial_threshold)
print("Target FPR:", target_fpr)


# Baseline
baseline_predictions = (
    stream_scores >= initial_threshold
)

baseline_result = metrics(
    baseline_predictions, stream_labels
)



detector = ADWIN(delta=DELTA)

pending = deque()
normal_window = deque(maxlen=WINDOW_SIZE)

adaptive_predictions = []

current_threshold = initial_threshold

normal_seen = 0
last_update = 0

drift_count = 0
drift_steps = []
threshold_changes = []

print("\nDELAYED ADWIN EVALUATION STARTED")


for i, (step, score, label) in enumerate(
    zip(stream_steps, stream_scores, stream_labels)
):

    drift_this_step = False


    while (
        pending
        and pending[0][0] <= step - DELAY_STEPS
    ):

        old_step, old_score, old_label, old_prediction = (
            pending.popleft()
        )


        if old_label == 0:

            normal_seen += 1

            normal_window.append(old_score)

            detector.update(float(old_prediction))

            if detector.drift_detected:

                drift_count += 1
                drift_this_step = True


    if (
        drift_this_step
        and len(normal_window) >= MIN_NORMALS
        and normal_seen - last_update >= COOLDOWN_NORMALS
    ):

        new_threshold = float(
            np.quantile(
                np.asarray(normal_window),
                1 - target_fpr
            )
        )

        old_threshold = current_threshold

        if abs(new_threshold - old_threshold) > 1e-6:

            current_threshold = new_threshold

            threshold_changes.append({
                "step": int(step),
                "old": old_threshold,
                "new": current_threshold
            })

        last_update = normal_seen
        drift_steps.append(int(step))


    prediction = bool(score >= current_threshold)

    adaptive_predictions.append(prediction)


    pending.append((
        int(step),
        float(score),
        int(label),
        prediction
    ))

    if (i + 1) % 100000 == 0:
        print(f"Processed: {i + 1:,}")


adaptive_predictions = np.asarray(
    adaptive_predictions, dtype=bool
)

adaptive_result = metrics(
    adaptive_predictions, stream_labels
)



print("\nBASELINE RESULTS")
print(baseline_result)

print("\nDELAYED ADAPTIVE RESULTS")
print(adaptive_result)

print("\nDRIFT DETECTIONS:", drift_count)
print("THRESHOLD CHANGES:", len(threshold_changes))
print("FINAL THRESHOLD:", current_threshold)

print("Labels still pending:", len(pending))


results = {
    "label_delay_hours": DELAY_STEPS,
    "calibration_steps": [
        int(unique_steps[0]),
        int(unique_steps[n_cal - 1])
    ],
    "evaluation_steps": [
        int(unique_steps[n_cal]),
        int(unique_steps[-1])
    ],
    "initial_threshold": initial_threshold,
    "target_fpr": target_fpr,
    "final_threshold": current_threshold,
    "drift_detections": drift_count,
    "drift_steps": drift_steps,
    "threshold_changes": threshold_changes,
    "baseline": baseline_result,
    "adaptive": adaptive_result
}

with open(
    MODEL_DIR / "delayed_adaptive_results.json",
    "w"
) as f:

    json.dump(results, f, indent=4)

print("\nDELAYED ADWIN EVALUATION COMPLETED")
