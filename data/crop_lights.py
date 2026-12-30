"""Crop YOLO drafts from original photos. Keep source hints separate from labels."""
import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent / "cropped_lights"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def contact_sheet(tiles, dest):
    canvas = np.full((96 * ((len(tiles)+5)//6), 192 * 6, 3), 30, np.uint8)
    for i, (crop, caption) in enumerate(tiles):
        h, w = crop.shape[:2]
        scale = min(182/w, 65/h)
        a, b = max(1, round(w*scale)), max(1, round(h*scale))
        x, y = 192*(i%6), 96*(i//6)
        left, top = x+(192-a)//2, y+(68-b)//2
        canvas[top:top+b, left:left+a] = cv2.resize(crop, (a,b))
        cv2.putText(canvas, caption, (x+4,y+86), 0, .43, (255,235,180), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(dest), canvas):
        raise OSError(dest)


def build(batch, dest, decisions):
    sources = read_csv(batch / "manifest.csv")
    images = {Path(r["image"]).name: r for r in sources}
    if len(images) != len(sources):
        raise ValueError("Repeated source name")
    annotations = read_csv(batch / "boxes.csv")
    if not annotations:
        raise ValueError("No boxes")
    records, seen, used, pages = [], set(), set(), {}
    last = None
    for number, box in enumerate(annotations, 1):
        name = box["image"]
        row = images[name]
        if last != name:
            path = batch / row["image"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Changed image: {name}")
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(name)
            last = name
        used.add(name)
        coords = tuple(int(box[k]) for k in ("xmin","ymin","xmax","ymax"))
        x, y, right, bottom = coords
        h, w = image.shape[:2]
        if not (0 <= x < right <= w and 0 <= y < bottom <= h):
            raise ValueError(box)
        uid = hashlib.sha256(f"{row['sha256']}:{coords}".encode()).hexdigest()[:16]
        if uid in seen:
            raise ValueError(f"Repeated crop: {box}")
        seen.add(uid)
        crop = image[y:bottom, x:right].copy()
        room, pos, state = row["room"], row["position"], row["source_state"]
        label = decisions.get(uid, "")
        if label not in ("", "ON", "OFF", "REJECT"):
            raise ValueError(f"Invalid decision: {label}")
        flags = []
        if room == "2203":
            flags.append("check_panel_or_glass")
        if room == "A4_203" and (pos, state) in {("B","toi"), ("C","sang")}:
            flags.append("check_mixed_lighting")
        if min(crop.shape[:2]) < 16:
            flags.append("small")
        if x == 0 or y == 0 or right == w or bottom == h:
            flags.append("at_edge")
        split = row["split"]
        if split not in {"train","val","test","pending"} or Path(room).name != room or room in {"",".."}:
            raise ValueError(row)
        rel = Path(label or "review") / split / room / (uid + ".png")
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(target), crop):
            raise OSError(target)
        group = f"{room}_{pos}_{state}"
        tiles = pages.setdefault(group, [])
        page = f"{group}_{len(tiles)//36+1:02d}.jpg"
        tiles.append((crop, f"#{number}  {right-x}x{bottom-y}  {label}"))
        records.append(dict(number=number, crop_id=uid, decision=label, room=room,
                            split=split, source_state=state, flags="|".join(flags),
                            sheet=page, path=rel.as_posix(), **box))
    if decisions.keys() - seen:
        raise ValueError("Unknown crop IDs in review file")
    if any(len({r["split"] for r in sources if r["room"] == room}) > 1
           for room in {r["room"] for r in sources}):
        raise ValueError("Room appears in multiple splits")
    (dest / "sheets").mkdir()
    for group, tiles in pages.items():
        for i in range(0,len(tiles),36):
            contact_sheet(tiles[i:i+36], dest / "sheets" / f"{group}_{i//36+1:02d}.jpg")
    write_csv(dest / "crops.csv", records)
    missing = sorted(images.keys() - used)
    (dest / "unboxed.txt").write_text("\n".join(missing), encoding="utf8")
    print(len(used), "sources,", len(missing), "unboxed,", len(records), "crops")
    print(Counter(r["decision"] or "review" for r in records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--review", type=Path, help="Edited copy of crops.csv with decisions")
    args = parser.parse_args()
    decisions = {}
    if args.review:
        for row in read_csv(args.review):
            uid = row["crop_id"]
            if uid in decisions:
                raise ValueError(f"Repeated ID: {uid}")
            decisions[uid] = row["decision"].strip().upper()
    key = hashlib.sha256(Path(__file__).read_bytes())
    for name in ("manifest.csv", "boxes.csv"):
        key.update((args.batch/name).read_bytes())
    key.update(json.dumps(decisions,sort_keys=True).encode())
    root = ROOT / args.batch.resolve().name
    root.mkdir(parents=True, exist_ok=True)
    output = root / key.hexdigest()[:12]
    if not output.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "result"
            stage.mkdir()
            build(args.batch, stage, decisions)
            stage.rename(output)
    else:
        for row in read_csv(output / "crops.csv"):
            if not (output / row["path"]).is_file():
                raise ValueError("Missing crop. Move incomplete result aside and retry.")
        print("Reusing existing crops")
    print(output)


if __name__ == "__main__":
    main()

