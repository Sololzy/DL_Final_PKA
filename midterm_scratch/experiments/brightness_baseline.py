"""OpenCV mean-brightness baseline for crops produced by data/crop_lights.py."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "brightness"
SPLITS = {"train", "val", "test", "pending"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_data(folders, plan, test):
    assignments = {}
    if plan:
        for row in read_csv(plan):
            room = row["room"].strip()
            if room in assignments:
                raise ValueError(f"Repeated room in plan: {room}")
            assignments[room] = row["split"].strip()
    records, seen, rooms = [], set(), {}
    for batch, folder in enumerate(folders, 1):
        for row in read_csv(folder / "crops.csv"):
            uid, room = row["crop_id"], row["room"].strip()
            label = row["decision"].strip().upper()
            split = assignments.get(room, "pending") if plan else row["split"]
            if not room or not uid or uid in seen:
                raise ValueError(f"Missing room/ID or repeated crop: {uid}")
            if split not in SPLITS or rooms.setdefault(room, split) != split:
                raise ValueError(f"Invalid or conflicting split for {room}")
            if label not in {"", "REJECT", "ON", "OFF"}:
                raise ValueError(f"Unknown decision for {uid}: {label}")
            seen.add(uid)
            if split == "test" and not test:
                continue
            path = (folder / row["path"]).resolve()
            if not path.is_relative_to(folder.resolve()):
                raise ValueError(f"Invalid crop path: {path}")
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Unreadable crop: {path}")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            records.append(dict(batch=batch, crop_id=uid, room=room, split=split,
                                decision=label, mean_gray=float(gray.mean()),
                                image=row["image"], path=row["path"], flags=row.get("flags","")))
    if plan and not set(rooms).intersection(assignments):
        raise ValueError("No room in the plan matches these crops")
    return records, not plan and set(rooms.values()) == {"pending"}


def fit(train):
    """Maximize balanced accuracy. Use midpoints; ties prefer fewer false positives."""
    values = np.array([r["mean_gray"] for r in train])
    on = np.array([r["decision"] == "ON" for r in train], dtype=int)
    pos, neg = int(on.sum()), len(on) - int(on.sum())
    if min(pos, neg) == 0:
        raise ValueError("Each training fold needs both ON and OFF examples")
    levels, groups = np.unique(values, return_inverse=True)
    tp = pos - np.r_[0, np.cumsum(np.bincount(groups, weights=on))]
    fp = neg - np.r_[0, np.cumsum(np.bincount(groups, weights=1-on))]
    cuts = np.r_[0., (levels[1:] + levels[:-1])/2, 256.]
    # Integer-scaled balanced accuracy avoids floating-point tie differences.
    scores = tp*neg + (neg-fp)*pos
    i = int(np.flatnonzero(scores == scores.max())[-1])
    return float(cuts[i])


def metrics(rows):
    counts = Counter(r["outcome"] for r in rows)
    tn, fp, fn, tp = (counts[k] for k in ("TN","FP","FN","TP"))
    def ratio(a, b):
        return a/b if b else None
    return dict(n=len(rows), TN=tn, FP=fp, FN=fn, TP=tp,
                accuracy=ratio(tn+tp, len(rows)), precision=ratio(tp,tp+fp),
                recall=ratio(tp,tp+fn), f1=ratio(2*tp,2*tp+fp+fn),
                false_positive_rate=ratio(fp,fp+tn))


def evaluate(rows, exploratory, test=False):
    labeled = [r for r in rows if r["decision"] in {"ON","OFF"}]
    if exploratory:
        rooms = sorted({r["room"] for r in labeled})
        if len(rooms) < 2 or test:
            raise ValueError("Need two labeled rooms for exploration. --test needs an explicit split.")
        folds = [(room, [r for r in labeled if r["room"] != room],
                  [r for r in labeled if r["room"] == room]) for room in rooms]
        training = labeled
    else:
        training = [r for r in labeled if r["split"] == "train"]
        split = "test" if test else "val"
        folds = [(split, training, [r for r in labeled if r["split"] == split])]
    results, predictions = [], []
    for name, train, held in folds:
        if not held:
            raise ValueError(f"No labeled images for {name}")
        train_rooms = sorted({r["room"] for r in train})
        held_rooms = sorted({r["room"] for r in held})
        if set(train_rooms) & set(held_rooms):
            raise ValueError("Room leakage")
        threshold = fit(train)
        evaluated = []
        for row in held:
            predicted = "ON" if row["mean_gray"] >= threshold else "OFF"
            outcome = ("T" if predicted == row["decision"] else "F") + ("P" if predicted == "ON" else "N")
            evaluated.append(dict(row, fold=name, threshold=threshold, predicted=predicted,
                                  outcome=outcome, margin=row["mean_gray"]-threshold))
        results.append(dict(fold=name, train_rooms=train_rooms, held_rooms=held_rooms,
                            n_train=len(train), threshold=threshold, **metrics(evaluated)))
        predictions.extend(evaluated)
    model = dict(rule="ON if mean_gray >= threshold else OFF", grayscale="OpenCV BGR2GRAY uint8",
                 threshold=fit(training), n_train=len(training),
                 rooms=sorted({r["room"] for r in training}),
                 scope="exploratory refit; not used for held-out scores" if exploratory else "train only")
    return results, predictions, model


def main():
    if __package__:
        from .brightness_plots import plot_results
    else:
        from brightness_plots import plot_results
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path, help="Non-overlapping folders containing crops.csv")
    parser.add_argument("--splits", type=Path, help="CSV room,split overriding original splits")
    parser.add_argument("--test", action="store_true", help="Evaluate test instead of validation")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    rows, exploratory = load_data(args.folders, args.splits, args.test)
    folds, predictions, model = evaluate(rows, exploratory, args.test)
    mode = "leave-one-room-out" if exploratory else ("test" if args.test else "val")
    summary = dict(mode=mode, objective="balanced accuracy, then fewer FP", positive="ON",
                   counts=dict(Counter(r["decision"] or "review" for r in rows)),
                   folds=folds, pooled=metrics(predictions))
    key = hashlib.sha256(json.dumps([rows, summary, model]).encode()).hexdigest()[:12]
    dest = args.output / (mode + "-" + key)
    dest.mkdir(parents=True, exist_ok=True)
    hard = sorted((r for r in predictions if r["outcome"] == "FP"),
                  key=lambda r: -r["margin"])
    write_csv(dest / "brightness.csv", rows, list(rows[0]))
    write_csv(dest / "predictions.csv", predictions, list(predictions[0]))
    write_csv(dest / "hard_negatives.csv", hard, list(predictions[0]))
    by_view = {}
    for r in predictions:
        # The data pipeline names images ROOM_POSITION_STATE_FRAME.jpg.
        prefix = r["room"] + "_"
        view = r["image"][len(prefix):].split("_")[0] if r["image"].startswith(prefix) else ""
        by_view.setdefault((r["room"], view), []).append(r)
    view_scores = [dict(room=room, position=view, **metrics(items))
                   for (room, view), items in sorted(by_view.items())]
    write_csv(dest / "by_view.csv", view_scores, list(view_scores[0]))
    for name, data in [("metrics",summary), ("model",model)]:
        (dest / (name + ".json")).write_text(json.dumps(data,indent=2),encoding="utf8")
    plot_results(dest, folds, predictions, summary, hard, args.folders)
    print(dest)
    print(json.dumps(summary,indent=2))
    print("Refit threshold:", model["threshold"])


if __name__ == "__main__":
    main()

