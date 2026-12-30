"""Run after extract_frames.py. Review flags are hints, never deletion rules."""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from extract_frames import DATA, NAME

RAW = DATA / "raw_videos"
FRAMES = DATA / "frames"
OUT = FRAMES / "_review"


def samples(path):
    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        yield path, "still", ""
        return
    folder = FRAMES / path.relative_to(RAW).with_suffix("")
    info = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    if info["key"][:3] != [path.name, path.stat().st_size, path.stat().st_mtime_ns]:
        raise ValueError(f"Stale extraction: {path}")
    with (folder / "frames.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["status"] == "saved":
                yield folder / row["image"], "frame", row["seconds"]


def thumbnail(image, label):
    tile = np.zeros((165, 240, 3), np.uint8)
    h, w = image.shape[:2]
    ratio = min(240 / w, 135 / h)
    x, y = round(w * ratio), round(h * ratio)
    left = (240 - x) // 2
    tile[:y, left:left+x] = cv2.resize(image, (x, y), interpolation=cv2.INTER_AREA)
    cv2.putText(tile, label, (4, 155), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def sheet(name, tiles, cols):
    if not tiles:
        return
    padded = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    grid = np.vstack([np.hstack(padded[i:i+cols]) for i in range(0, len(padded), cols)])
    if not cv2.imwrite(str(OUT / name), grid):
        raise OSError(name)


def main():
    OUT.mkdir(exist_ok=True)
    seen, coverage, overview, rows = {}, {}, [], []
    for source in sorted(RAW.rglob("*")):
        if source.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".jpg", ".jpeg", ".png"}:
            continue
        match = NAME.fullmatch(source.stem)
        if not match:
            print("Unrecognized:", source)
            continue
        room, pos, state = match.groups()
        slots = coverage.setdefault(room, set())
        tiles = []
        for path, kind, seconds in samples(source):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unreadable: {path}")
            if kind == "frame":
                slots.add((pos.upper(), state.lower()))
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            sharp = round(cv2.Laplacian(gray, cv2.CV_64F).var(), 2)
            mean = round(gray.mean(), 2)
            digest = hashlib.sha256(image.tobytes()).digest()
            rel = path.relative_to(DATA).as_posix()
            duplicate = seen.get(digest, "")
            seen.setdefault(digest, rel)
            flags = [label for check, label in [(sharp < 25, "soft"), (mean < 30, "dark"),
                     (mean > 225, "bright"), (bool(duplicate), "duplicate")] if check]
            rows.append([rel, kind, room, pos.upper(), state.lower(), seconds,
                         gray.shape[1], gray.shape[0], sharp, mean, duplicate, "|".join(flags)])
            tiles.append(thumbnail(image, (seconds + "s" if seconds else "still") + " " + " ".join(flags)))
        if tiles:
            sheet(source.name + ".jpg", tiles, 5)
            tile = tiles[len(tiles)//2].copy()
            tile[135:] = 0
            cv2.putText(tile, source.name, (4, 155), cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1, cv2.LINE_AA)
            overview.append(tile)
    sheet("overview.jpg", overview, 6)
    with (OUT / "quality.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "kind", "room", "position", "source_state", "seconds",
                         "width", "height", "laplacian", "mean_gray", "duplicate_of", "flags"])
        writer.writerows(rows)
    for room, slots in coverage.items():
        print(room, "missing video frames:", [p+"_"+s for p in "ABC" for s in ("sang","toi") if (p,s) not in slots])
    print(len(rows), "images,", sum(bool(r[-1]) for r in rows), "flagged")


if __name__ == "__main__":
    main()

