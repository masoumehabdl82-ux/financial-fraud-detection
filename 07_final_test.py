
import csv
import gzip
import json
from pathlib import Path
from collections import OrderedDict, deque
from itertools import groupby

import numpy as np
import torch
import torch.nn as nn
from river.drift import ADWIN



BASE = Path(__file__).parent
GRAPH = BASE / "dataset" / "processed" / "graph"
MODEL_DIR = BASE / "models"

K = 5
CACHE = 150_000
BATCH_SIZE = 2048

DELAY = 24
START_STEP = 403

DELTA = 0.002
WINDOW_SIZE = 50_000
MIN_NORMALS = 10_000
COOLDOWN = 5_000

torch.set_num_threads(2)



class TemporalGraphGRU(nn.Module):

    def __init__(self):
        super().__init__()

        self.gru = nn.GRU(4, 16, batch_first=True)

        self.current = nn.Sequential(
            nn.Linear(9, 16),
            nn.ReLU()
        )

        self.head = nn.Sequential(
            nn.Linear(48, 32),
            nn.ReLU(),
            nn.Dropout(.2),
            nn.Linear(32, 1)
        )

    def encode(self, x, lengths):

        out, _ = self.gru(x)

        idx = (lengths - 1).clamp(min=0)

        z = out[torch.arange(x.size(0)), idx]

        return z * (lengths > 0).float().unsqueeze(1)

    def forward(self, x, s, d, sl, dl):

        z = torch.cat([
            self.encode(s, sl),
            self.encode(d, dl),
            self.current(x)
        ], dim=1)

        return self.head(z).squeeze(1)



history = OrderedDict()


def money(x):
    return float(np.log1p(max(float(x), 0.0)) / 20.0)


def get_sequence(node, step):

    events = history.get(node)

    if events is None:
        return [[0.0] * 4 for _ in range(K)], 0

    history.move_to_end(node)

    sequence = [
        [
            amount,
            typ,
            role,
            max(0.0, (step - event_step) / 743.0)
        ]
        for amount, typ, role, event_step in events
    ]

    length = len(sequence)

    sequence += [
        [0.0] * 4 for _ in range(K - length)
    ]

    return sequence, length


def make_event(row, step):

    return (
        int(row["src"]),
        int(row["dst"]),
        money(row["amount"]),
        int(row["type_id"]) / 4.0,
        step
    )


def make_features(row, step):

    src = int(row["src"])
    dst = int(row["dst"])

    typ = int(row["type_id"])

    current = [
        money(row["amount"]),
        *[float(i == typ) for i in range(5)],
        money(row["oldbalanceOrg"]),
        money(row["oldbalanceDest"]),
        step / 743.0
    ]

    s, sl = get_sequence(src, step)
    d, dl = get_sequence(dst, step)

    return current, s, d, sl, dl


def update_history(events):

    for src, dst, amount, typ, step in events:

        for node, role in ((src, 0.0), (dst, 1.0)):

            if node in history:
                history.move_to_end(node)
            else:
                history[node] = deque(maxlen=K)

            history[node].append(
                (amount, typ, role, step)
            )

            if len(history) > CACHE:
                history.popitem(last=False)


def warmup(path):

    print("Loading history:", path.name)

    with gzip.open(
        path, "rt", newline="", encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for step, rows in groupby(
            reader, key=lambda r: int(r["step"])
        ):

            events = [
                make_event(row, step)
                for row in rows
            ]

            update_history(events)

    print("History ready.")



def calculate_metrics(pred, y):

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
        "FN": fn,
        "TN": tn
    }


def find_threshold(scores, labels):

    candidates = np.unique(
        np.quantile(
            scores,
            np.linspace(0.001, 0.999, 200)
        )
    )

    best_f1 = -1
    best_threshold = 0.5

    for threshold in candidates:

        result = calculate_metrics(
            scores >= threshold,
            labels
        )

        if result["f1"] > best_f1:

            best_f1 = result["f1"]
            best_threshold = float(threshold)

    return best_threshold


validation = np.load(
    MODEL_DIR / "validation_scores.npz"
)

val_scores = validation["scores"]
val_labels = validation["labels"].astype(np.int8)

initial_threshold = find_threshold(
    val_scores, val_labels
)

normal_scores = val_scores[val_labels == 0]

target_fpr = float(
    np.mean(normal_scores >= initial_threshold)
)

print("Initial threshold:", initial_threshold)
print("Target FPR:", target_fpr)



checkpoint = torch.load(
    MODEL_DIR / "temporal_graph_gru.pt",
    map_location="cpu"
)

model = TemporalGraphGRU()

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("\nMODEL LOADED")



warmup(GRAPH / "train_compact.csv.gz")
warmup(GRAPH / "validation_compact.csv.gz")



detector = ADWIN(delta=DELTA)

normal_window = deque(maxlen=WINDOW_SIZE)

pending_labels = deque()

baseline_predictions = []
adaptive_predictions = []
all_labels = []

current_threshold = initial_threshold

normal_seen = 0
last_update = -COOLDOWN

drift_count = 0
drift_steps = []
threshold_changes = []

warmup_transactions = 0
total = 0


def predict_batch(batch):

    x, s, d, sl, dl = batch

    tensors = [
        torch.tensor(np.asarray(x), dtype=torch.float32),
        torch.tensor(np.asarray(s), dtype=torch.float32),
        torch.tensor(np.asarray(d), dtype=torch.float32),
        torch.tensor(sl, dtype=torch.long),
        torch.tensor(dl, dtype=torch.long)
    ]

    with torch.no_grad():

        return torch.sigmoid(
            model(*tensors)
        ).numpy()


print("\nDELAYED FINAL TEST STARTED")

test_file = GRAPH / "test_compact.csv.gz"

with gzip.open(
    test_file, "rt", newline="", encoding="utf-8"
) as f:

    reader = csv.DictReader(f)

    for step, rows in groupby(
        reader, key=lambda r: int(r["step"])
    ):

        # RELEASE MATURED LABELS
        while (
            pending_labels
            and pending_labels[0][0] <= step - DELAY
        ):

            old_step, old_score, old_label, old_prediction = (
                pending_labels.popleft()
            )

            if old_label == 0:

                normal_seen += 1

                normal_window.append(old_score)

                detector.update(
                    float(old_prediction)
                )

                if detector.drift_detected:

                    drift_count += 1

                    drift_steps.append(step)

                    if (
                        len(normal_window) >= MIN_NORMALS
                        and normal_seen - last_update >= COOLDOWN
                    ):

                        new_threshold = float(
                            np.quantile(
                                np.asarray(normal_window),
                                1 - target_fpr
                            )
                        )

                        new_threshold = min(
                            1.0, max(0.0, new_threshold)
                        )

                        old_threshold = current_threshold

                        if abs(
                            new_threshold - old_threshold
                        ) > 1e-6:

                            current_threshold = new_threshold

                            threshold_changes.append({
                                "step": int(step),
                                "old": old_threshold,
                                "new": current_threshold
                            })

                        last_update = normal_seen


        if step < START_STEP:

            events = [
                make_event(row, step)
                for row in rows
            ]

            update_history(events)

            warmup_transactions += len(events)

            continue


        batch = [[], [], [], [], []]

        step_scores = []
        step_labels = []
        events = []

        def flush():

            if not batch[0]:
                return

            probabilities = predict_batch(batch)

            step_scores.extend(
                probabilities.tolist()
            )

            for values in batch:
                values.clear()

        for row in rows:

            features = make_features(row, step)

            events.append(
                make_event(row, step)
            )

            for target, value in zip(batch, features):
                target.append(value)

            step_labels.append(
                int(row["label"])
            )

            if len(batch[0]) >= BATCH_SIZE:
                flush()

        flush()

        scores = np.asarray(
            step_scores, dtype=np.float32
        )

        labels = np.asarray(
            step_labels, dtype=np.int8
        )

        if len(scores) != len(labels):
            raise ValueError("Prediction-label mismatch.")


        base_pred = scores >= initial_threshold

        adaptive_pred = scores >= current_threshold

        baseline_predictions.extend(
            base_pred.tolist()
        )

        adaptive_predictions.extend(
            adaptive_pred.tolist()
        )

        all_labels.extend(
            labels.tolist()
        )


        for score, label, prediction in zip(
            scores, labels, adaptive_pred
        ):

            pending_labels.append((
                int(step),
                float(score),
                int(label),
                bool(prediction)
            ))


        update_history(events)

        total += len(labels)

        if total // 100000 != (
            total - len(labels)
        ) // 100000:

            print("Evaluated:", f"{total:,}")



baseline_result = calculate_metrics(
    np.asarray(baseline_predictions, dtype=bool),
    np.asarray(all_labels, dtype=np.int8)
)

adaptive_result = calculate_metrics(
    np.asarray(adaptive_predictions, dtype=bool),
    np.asarray(all_labels, dtype=np.int8)
)


results = {
    "label_delay_hours": DELAY,
    "evaluation_start_step": START_STEP,
    "warmup_transactions": warmup_transactions,
    "evaluation_transactions": total,
    "initial_threshold": initial_threshold,
    "final_threshold": current_threshold,
    "target_fpr": target_fpr,
    "drift_detections": drift_count,
    "drift_steps": drift_steps,
    "threshold_changes": threshold_changes,
    "pending_labels_at_end": len(pending_labels),
    "baseline": baseline_result,
    "adaptive": adaptive_result
}


print("\nBASELINE RESULTS")
print(json.dumps(baseline_result, indent=4))

print("\nADAPTIVE RESULTS")
print(json.dumps(adaptive_result, indent=4))

print("\nDRIFT DETECTIONS:", drift_count)
print("THRESHOLD CHANGES:", len(threshold_changes))
print("FINAL THRESHOLD:", current_threshold)

print("\nEVALUATED TRANSACTIONS:", total)
print("PENDING LABELS:", len(pending_labels))


output = MODEL_DIR / "delayed_final_test_results.json"

with open(output, "w") as f:
    json.dump(results, f, indent=4)

print("\nDELAYED FINAL TEST COMPLETED")
print("Results saved:", output)
