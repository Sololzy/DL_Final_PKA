"""Prepare local annotation batches. No network calls or automatic class labels."""
import argparse
import csv
import hashlib
import io
import shutil
import tempfile
from collections import defaultdict, Counter
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent
REPORT = DATA / "frames/_review/quality.csv"
ROOT = DATA / "yolo_dataset/roboflow"


def choose(rows, limit):
    """Start with a sharp frame, then maximize distance to the closest pick."""
    if len(rows) <= limit:
        return rows
    features = []
    for row in rows:
        image = cv2.imread(str(DATA / row["path"]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(row["path"])
        features.append(cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32))
    seconds = np.array([float(r["seconds"] or 0) for r in rows])
    times = (seconds - seconds.min()) / max(1, np.ptp(seconds))
    sharp = np.array([float(r["laplacian"]) for r in rows])
    index = int(sharp.argmax())
    nearest = np.full(len(rows), np.inf)
    selected = []
    features = np.stack(features)
    while len(selected) < limit:
        selected.append(index)
        visual = np.abs(features - features[index]).mean(axis=(1, 2))
        distance = visual + 10 * np.abs(times - times[index])
        nearest = np.minimum(nearest, distance)
        nearest[selected] = -1
        index = int(nearest.argmax())
    return [rows[i] for i in sorted(selected)]


def room_plan(rooms, filename):
    plan = {room: "pending" for room in rooms}
    if filename:
        seen = set()
        with filename.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                room, split = row["room"].strip(), row["split"].strip()
                if room not in rooms or room in seen or split not in {"train", "val", "test", "pending"}:
                    raise ValueError(f"Invalid or repeated room assignment: {row}")
                plan[room] = split
                seen.add(room)
    return plan


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-view", type=int, default=5, help="maximum per room, position and state")
    parser.add_argument("--splits", type=Path, help="CSV with room,split columns. Missing rooms stay pending.")
    args = parser.parse_args()
    if args.per_view < 1:
        parser.error("--per-view must be positive")
    groups = defaultdict(list)
    with REPORT.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if not row["flags"] and not row["duplicate_of"]:
            groups[row["room"], row["position"], row["source_state"]].append(row)
    if not groups:
        parser.error("No eligible images. Run review_frames.py first.")
    plan = room_plan({r["room"] for r in rows}, args.splits)
    manifest = io.StringIO(newline="")
    writer = csv.writer(manifest)
    writer.writerow(["image", "split", *rows[0], "sha256"])
    files = {}
    counts = Counter()
    for key, candidates in sorted(groups.items()):
        room, pos, state = key
        for row in choose(candidates, args.per_view):
            source = DATA / row["path"]
            name = source.name if row["kind"] == "frame" else source.stem + "_still" + source.suffix
            if name.casefold() in files:
                raise ValueError(f"Duplicate image name: {name}")
            relative = Path("images", plan[room], room, name)
            checksum = digest(source)
            files[name.casefold()] = (source, relative, checksum)
            writer.writerow([relative.as_posix(), plan[room], *row.values(), checksum])
            counts[room, state] += 1
    content = manifest.getvalue().encode("utf8")
    target = ROOT / hashlib.sha256(content).hexdigest()[:12]
    ROOT.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            stage = Path(tmp) / "batch"
            for source, relative, checksum in files.values():
                dest = stage / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
                if digest(dest) != checksum:
                    raise ValueError(f"Copy failed: {dest}")
            (stage / "manifest.csv").write_bytes(content)
            with (stage / "rooms.csv").open("w", newline="", encoding="utf8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["room", "split"])
                writer.writerows(sorted(plan.items()))
            stage.rename(target)
    else:
        if (target / "manifest.csv").read_bytes() != content or any(
                digest(target / rel) != sha for _, rel, sha in files.values()):
            raise ValueError("Existing batch modified. Move it aside before rebuilding.")
        print("Reused verified batch")
    print(target)
    print(len(files), "selected from", len(rows), "inputs")
    for room in sorted(plan):
        print(room, plan[room], "sang", counts[room, "sang"], "toi", counts[room, "toi"])


if __name__ == "__main__":
    main()

