"""Run with python -m unittest discover -s midterm_scratch/experiments."""
import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from brightness_baseline import evaluate, fit, load_data, metrics


class TestBrightness(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        with (self.root / "crops.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow("crop_id,decision,room,split,path,image".split(","))
            for i, (room, label, gray) in enumerate([
                ("A","OFF",40), ("A","ON",160), ("B","OFF",120),
                ("B","ON",210), ("A","",220), ("B","REJECT",0), ("C","ON",50)
            ]):
                path = f"{i}.png"
                cv2.imwrite(str(self.root / path), np.full((3,3), gray, np.uint8))
                writer.writerow([i,label,room,"pending",path,room+"_A_frame.jpg"])

    def test_fixed_split(self):
        plan = self.root / "plan.csv"
        plan.write_text("room,split\nA,train\nB,val\nC,test\n")
        rows, auto = load_data([self.root], plan, False)
        self.assertNotIn("C", {r["room"] for r in rows})
        folds, predictions, model = evaluate(rows, auto)
        self.assertEqual(model["threshold"], 100)
        self.assertEqual(folds[0]["FP"], 1)
        self.assertEqual(len(predictions), 2)
        rows, auto = load_data([self.root], plan, True)
        folds, test, final = evaluate(rows, auto, True)
        self.assertEqual(model, final)
        self.assertEqual(len(test), 1)
        self.assertEqual(test[0]["outcome"], "FN")
        self.assertIsNone(metrics(test)["precision"])

    def test_room_isolation(self):
        rows, auto = load_data([self.root], None, False)
        folds, predictions, _ = evaluate(rows, auto)
        self.assertEqual(len(predictions), 5)
        self.assertEqual(len(folds), 3)
        for fold in folds:
            self.assertNotIn(fold["fold"], fold["train_rooms"])
        with self.assertRaises(ValueError):
            load_data([self.root, self.root], None, False)

    def test_no_single_class(self):
        with self.assertRaises(ValueError):
            fit([dict(mean_gray=135,decision="ON")])


if __name__ == "__main__":
    unittest.main()

