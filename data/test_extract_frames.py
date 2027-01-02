"""Source naming and frame extraction checks using synthetic video."""
import argparse
import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from extract_frames import extract, parse_source


class TestExtraction(unittest.TestCase):
    def test_source_names(self):
        cases = {
            "room/2203_C_sang.mp4": ("2203", "C", "sang"),
            "room/A6_103_b_toi_02.mp4": ("A6_103", "B", "toi"),
            "room/A7_202_A_mixed.mp4": ("A7_202", "A", "mixed"),
            "A7_202_nua_sang_toi/A7_202_A.mp4": ("A7_202", "A", "mixed"),
            "A7_202_nua_sang_toi/A7_202_C.jpg": ("A7_202", "C", "mixed"),
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(parse_source(path), expected)
        for path in ("room/A7_202_A.mp4",
                     "A2_101_nua_sang_toi/A7_202_A.mp4",
                     "A7_202_nua_sang_toi/A7_202_D.mp4"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                parse_source(path)

    def test_trim_and_reuse_with_mixed_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "A7_202_nua_sang_toi"
            folder.mkdir()
            video = folder / "A7_202_A.avi"
            writer = cv2.VideoWriter(str(video),
                                     cv2.VideoWriter_fourcc(*"MJPG"),
                                     10, (64, 48))
            self.assertTrue(writer.isOpened())
            try:
                rng = np.random.default_rng(4)
                for _ in range(40):
                    writer.write(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
            finally:
                writer.release()
            args = argparse.Namespace(interval=1, trim=2, blur=0, diff=0)
            target = root / "frames"
            self.assertTrue(extract(video, target, args).startswith("saved "))
            with (target / "frames.csv").open(encoding="utf8", newline="") as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual([int(r["frame"]) for r in records], [0, 10])
            self.assertTrue(all(r["video_state"] == "mixed" for r in records))
            self.assertTrue(all(r["room"] == "A7_202" for r in records))
            self.assertEqual(extract(video, target, args), "skip 2")


if __name__ == "__main__":
    unittest.main()
