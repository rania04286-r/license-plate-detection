
import unittest
import json
from pathlib import Path

import pandas as pd


class TestAlmaStage4(unittest.TestCase):

    def setUp(self):
        path = Path("results/stage4/alma_thresholds")

        self.df = pd.read_csv(path / "results_table.csv")

        self.settings = json.loads(
            (path / "settings.json").read_text()
        )

    def test_number_of_experiments(self):
        self.assertEqual(len(self.df), 32)

    def test_holdout_only(self):
        self.assertEqual(self.settings["split"], "val")
        self.assertEqual(self.settings["val_half"], "hold")
        self.assertTrue((self.df["images"] == 774).all())

    def test_plate_count(self):
        self.assertTrue(
            ((self.df["tp"] + self.df["fn"]) == 815).all()
        )

    def test_nms_values(self):
        self.assertEqual(
            set(self.df["nms_iou"]),
            {0.2, 0.3, 0.4, 0.5}
        )

    def test_f1_calculation(self):
        for _, row in self.df.iterrows():
            expected = (
                2 * row["tp"] /
                (2 * row["tp"] + row["fp"] + row["fn"])
            )
            self.assertAlmostEqual(
                row["f1"], expected, places=4
            )


if __name__ == "__main__":
    unittest.main()
