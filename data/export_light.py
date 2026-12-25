"""Export one-class YOLO drafts and local previews from editable pixel boxes."""
import argparse
import csv
import hashlib
import zipfile
from pathlib import Path

import cv2


def export(batch):
    root = batch / "light_draft"
    root.mkdir(exist_ok=True)
    with (batch / "manifest.csv").open(encoding="utf8") as file:
        images = {Path(r["image"]).name: r for r in csv.DictReader(file)}
    boxes = {name: [] for name in images}
    with (batch / "boxes.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            name = row["image"]
            box = tuple(int(row[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
            if box in boxes[name]:
                raise ValueError(f"Duplicate box: {name} {box}")
            boxes[name].append(box)
    report = []
    archive = root / "light_draft.zip"
    with zipfile.ZipFile(archive.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("classes.txt", "light\n")
        for name, row in images.items():
            path = batch / row["image"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Image changed: {name}")
            im = cv2.imread(str(path))
            h, w = im.shape[:2]
            lines = []
            for x, y, right, bottom in boxes[name]:
                if not (0 <= x < right <= w and 0 <= y < bottom <= h):
                    raise ValueError(f"Invalid bounds: {name}")
                lines.append(f"0 {(x+right)/(2*w):.8f} {(y+bottom)/(2*h):.8f} "
                             f"{(right-x)/w:.8f} {(bottom-y)/h:.8f}\n")
                cv2.rectangle(im, (x, y), (right-1, bottom-1), (0, 190, 255), 2)
            if lines:
                z.write(path, "images/" + name)
                z.writestr("labels/" + path.stem + ".txt", "".join(lines))
            status = "unresolved" if not lines else "draft"
            if lines and row["room"] == "2203":
                status = "check_glass_or_ceiling"
            report.append([name, row["room"], row["source_state"], len(lines), status])
            preview = root / "preview" / row["room"]
            preview.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(preview / name), im):
                raise OSError(name)
    archive.with_suffix(".tmp").replace(archive)
    with (root / "review.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "room", "source_state", "boxes", "status"])
        writer.writerows(report)
    print(len(images), "images,", sum(bool(b) for b in boxes.values()), "annotated,",
          sum(map(len, boxes.values())), "boxes")
    print(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="Directory containing manifest.csv and boxes.csv")
    export(parser.parse_args().batch)

