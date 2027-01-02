"""Run from the repo: python data/extract_frames.py"""
import argparse
import csv
import json
import math
import re
import tempfile
from pathlib import Path

import cv2

DATA = Path(__file__).resolve().parent
NAME = re.compile(r"(.+)_([ABC])_(sang|toi|mixed)(?:_\d+)?", re.I)


def parse_source(path):
    """Read state from the name, or from a matching mixed-lighting folder."""
    path = Path(path)
    match = NAME.fullmatch(path.stem)
    if match:
        room, position, state = match.groups()
        return room, position.upper(), state.lower()
    bare = re.fullmatch(r"(.+)_([ABC])", path.stem, re.I)
    if bare:
        room, position = bare.groups()
        if path.parent.name.casefold() == (room + "_nua_sang_toi").casefold():
            return room, position.upper(), "mixed"
    raise ValueError("expected ROOM_A_sang[_01], ROOM_B_toi or ROOM_C_mixed; "
                     "ROOM_A is allowed inside ROOM_nua_sang_toi")


def extract(video, target, args):
    room, position, state = parse_source(video)
    stat = video.stat()
    key = [video.name, stat.st_size, stat.st_mtime_ns, args.interval,
           args.trim, args.blur, args.diff]
    if target.exists():
        info = json.loads((target / "summary.json").read_text(encoding="utf8"))
        if info["key"] == key and all((target / f).is_file() for f in info["images"] + ["frames.csv"]):
            return f"skip {len(info['images'])}"
        raise ValueError("output changed or incomplete, use a new --output directory")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp) / "frames"
        out.mkdir()
        cap = cv2.VideoCapture(str(video))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or count <= 0:
                raise ValueError("invalid video metadata")
            stop = count - args.trim * fps
            if stop <= 0:
                raise ValueError("video too short for trim")
            images, rows = [], []
            previous = None
            sample = 0
            for i in range(math.ceil(stop)):
                if not cap.grab():
                    raise ValueError(f"unexpected end at frame {i}")
                if i < round(sample * args.interval * fps):
                    continue
                sample += 1
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"cannot decode frame {i}")
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
                small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
                diff = None if previous is None else cv2.mean(cv2.absdiff(previous, small))[0]
                filename = ""
                if sharp < args.blur:
                    status = "blur"
                elif diff is not None and diff < args.diff:
                    status = "similar"
                else:
                    status = "saved"
                    filename = f"{video.stem}_{i:06d}.jpg"
                    if not cv2.imwrite(str(out / filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise OSError(filename)
                    images.append(filename)
                    previous = small
                rows.append([filename, room, position.upper(), state.lower(), i,
                             round(i / fps, 3), round(sharp, 2),
                             "" if diff is None else round(diff, 3), status])
        finally:
            cap.release()
        with (out / "frames.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image", "room", "position", "video_state", "frame",
                             "seconds", "laplacian", "difference", "status"])
            writer.writerows(rows)
        info = dict(key=key, images=images, fps=fps, frame_count=count)
        (out / "summary.json").write_text(json.dumps(info, indent=2), encoding="utf8")
        out.rename(target)
        return f"saved {len(images)}/{len(rows)}"


def main():
    parser = argparse.ArgumentParser(description="Extract classroom frames, keeping original resolution.")
    parser.add_argument("--input", type=Path, default=DATA / "raw_videos")
    parser.add_argument("--output", type=Path, default=DATA / "frames")
    parser.add_argument("--interval", type=float, default=1, help="seconds between samples")
    parser.add_argument("--trim", type=float, default=2, help="seconds excluded at end")
    parser.add_argument("--blur", type=float, default=25, help="minimum Laplacian variance")
    parser.add_argument("--diff", type=float, default=3, help="minimum mean absolute gray difference")
    args = parser.parse_args()
    if args.interval <= 0 or any(not math.isfinite(x) or x < 0 for x in
                                 (args.interval, args.trim, args.blur, args.diff)):
        parser.error("interval must be positive and thresholds finite and nonnegative")
    videos = sorted(p for p in args.input.rglob("*") if p.is_file()
                    and p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"})
    if not videos:
        parser.error(f"no videos in {args.input}")
    failed = False
    for video in videos:
        rel = video.relative_to(args.input)
        try:
            print(rel, extract(video, args.output / rel.with_suffix(""), args))
        except (OSError, ValueError, KeyError, cv2.error) as exc:
            print(rel, "ERROR", exc)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

