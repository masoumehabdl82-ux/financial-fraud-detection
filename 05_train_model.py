
import csv, gzip, math, random
from pathlib import Path
from collections import OrderedDict, deque
from itertools import groupby

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

BASE = Path(__file__).parent
G = BASE / "dataset" / "processed" / "graph"
OUT = BASE / "models"
OUT.mkdir(exist_ok=True)

K, CACHE, NEG_RATE, BATCH, EPOCHS = 5, 150_000, 0.01, 256, 5

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(2)

history = OrderedDict()


def money(x):
    return math.log1p(max(float(x), 0.0)) / 20.0


def seq(node, step):
    events = history.get(node)

    if events is None:
        return [[0.0] * 4 for _ in range(K)], 0

    history.move_to_end(node)

    a = [
        [v, t, r, max(0.0, (step - s) / 743.0)]
        for v, t, r, s in events
    ]

    n = len(a)
    return a + [[0.0] * 4 for _ in range(K - n)], n


def features(row):
    step = int(row["step"])
    src = int(row["src"])
    dst = int(row["dst"])

    amount = money(row["amount"])
    typ = int(row["type_id"])

    cur = [
        amount
    ] + [
        float(i == typ) for i in range(5)
    ] + [
        money(row["oldbalanceOrg"]),
        money(row["oldbalanceDest"]),
        step / 743.0
    ]

    s, sl = seq(src, step)
    d, dl = seq(dst, step)

    event = (src, dst, amount, typ / 4.0, step)

    return (cur, s, d, sl, dl), event


def update_step(events):
    # Update history after processing the complete time step.
    for src, dst, amount, type_value, step in events:

        for node, role in ((src, 0.0), (dst, 1.0)):

            if node in history:
                history.move_to_end(node)
            else:
                history[node] = deque(maxlen=K)

            history[node].append(
                (amount, type_value, role, step)
            )

            if len(history) > CACHE:
                history.popitem(last=False)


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
        ], 1)

        return self.head(z).squeeze(1)


def loss_fn(logits, y):

    p = torch.sigmoid(logits)

    pt = p * y + (1 - p) * (1 - y)

    alpha = .75 * y + .25 * (1 - y)

    bce = F.binary_cross_entropy_with_logits(
        logits, y, reduction="none"
    )

    return (alpha * (1 - pt).pow(2) * bce).mean()


# Full training timeline
train_arrays = [[], [], [], [], [], []]

rng = random.Random(42)

train_file = G / "train_compact.csv.gz"

print("Scanning full training split...")

with gzip.open(train_file, "rt", newline="", encoding="utf-8") as f:

    reader = csv.DictReader(f)

    n, last_step = 0, 0

    for step, rows in groupby(reader, key=lambda r: int(r["step"])):

        if step < last_step:
            raise ValueError("Training data is not sorted by step.")

        last_step = step
        pending = []

        for row in rows:

            n += 1
            y = int(row["label"])

            z, event = features(row)
            pending.append(event)

            if y or rng.random() < NEG_RATE:

                for arr, value in zip(train_arrays, (*z, y)):
                    arr.append(value)

            if n % 500_000 == 0:
                print(f"Scanned: {n:,}")

        update_step(pending)


X, S, D, SL, DL, Y = [
    np.asarray(
        a,
        dtype=np.int64 if i in (3, 4) else np.float32
    )
    for i, a in enumerate(train_arrays)
]

print(
    "Training samples:", len(Y),
    "| Fraud:", int(Y.sum()),
    "| Normal:", len(Y) - int(Y.sum())
)

ds = TensorDataset(*[
    torch.from_numpy(a)
    for a in (X, S, D, SL, DL, Y)
])

loader = DataLoader(
    ds, batch_size=BATCH, shuffle=True
)

model = TemporalGraphGRU()

opt = torch.optim.Adam(
    model.parameters(), lr=.001
)

print("\nTRAINING")

for epoch in range(EPOCHS):

    model.train()
    total = 0.0

    for x, s, d, sl, dl, y in loader:

        opt.zero_grad()

        loss = loss_fn(
            model(x, s, d, sl, dl), y
        )

        loss.backward()
        opt.step()

        total += loss.item()

    print(
        f"Epoch {epoch+1}/{EPOCHS} "
        f"| Loss: {total/len(loader):.6f}"
    )



model.eval()

score_parts = []
label_parts = []

batch = [[], [], [], [], [], []]


def flush():

    if not batch[0]:
        return

    x, s, d = [
        torch.tensor(np.asarray(batch[i]), dtype=torch.float32)
        for i in range(3)
    ]

    sl, dl = [
        torch.tensor(batch[i], dtype=torch.long)
        for i in (3, 4)
    ]

    with torch.no_grad():

        score_parts.append(
            torch.sigmoid(model(x, s, d, sl, dl)).numpy()
        )

    label_parts.append(
        np.asarray(batch[5], dtype=np.int8)
    )

    for a in batch:
        a.clear()


print("\nEvaluating real validation split...")

val_file = G / "validation_compact.csv.gz"

with gzip.open(val_file, "rt", newline="", encoding="utf-8") as f:

    reader = csv.DictReader(f)

    n, last_step = 0, 0

    for step, rows in groupby(reader, key=lambda r: int(r["step"])):

        if step < last_step:
            raise ValueError("Validation data is not sorted by step.")

        last_step = step
        pending = []

        for row in rows:

            n += 1

            z, event = features(row)
            pending.append(event)

            for arr, value in zip(
                batch, (*z, int(row["label"]))
            ):
                arr.append(value)

            if len(batch[0]) == 2048:
                flush()

            if n % 250_000 == 0:
                print(f"Validated: {n:,}")

        update_step(pending)

flush()

scores = np.concatenate(score_parts)
labels = np.concatenate(label_parts)


# Threshold selection
best = (0.0, 0.0, 0.0, 0.5)

for t in np.geomspace(1e-5, .5, 60):

    pred = scores >= t

    tp = np.sum(pred & (labels == 1))
    fp = np.sum(pred & (labels == 0))
    fn = np.sum((~pred) & (labels == 1))

    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)

    f1 = 2 * p * r / max(p + r, 1e-12)

    if f1 > best[0]:
        best = (float(f1), float(p), float(r), float(t))


print("\nVALIDATION TRANSACTIONS:", len(labels))
print("VALIDATION FRAUD:", int(labels.sum()))
print("Best threshold:", round(best[3], 6))
print("Precision:", round(best[1], 4))
print("Recall:", round(best[2], 4))
print("F1:", round(best[0], 4))



torch.save({
    "model_state_dict": model.state_dict(),
    "K_MAX": K,
    "threshold": best[3],
    "max_active_nodes": CACHE,
    "negative_keep_rate": NEG_RATE,
    "architecture": "TemporalGraphGRU"
}, OUT / "temporal_graph_gru.pt")

np.savez_compressed(
    OUT / "validation_scores.npz",
    scores=scores,
    labels=labels
)

print("\nMODEL AND VALIDATION SCORES SAVED")
print("PROCESS COMPLETED")
