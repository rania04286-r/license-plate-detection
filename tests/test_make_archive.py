import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_archive as ma


def complete_names():
    names = set(ma.REQUIRED)
    names |= {"notebooks/14_asmaa.ipynb", "notebooks/16_alma.ipynb", "results/stage4/x/settings.json"}
    names |= {"report/main.pdf", "report/main.tex", "demo/walkthrough.mp4"}
    return names


class Archive(unittest.TestCase):
    def test_a_complete_set_has_no_problems(self):
        self.assertEqual(ma.problems(complete_names(), "\\newcommand{\\FinalLocated}{0.9}"), [])

    def test_every_required_file_is_checked(self):
        for name in ma.REQUIRED:
            names = complete_names() - {name}
            self.assertIn(name, ma.problems(names, ""))

    def test_a_missing_video_is_reported(self):
        names = complete_names() - {"demo/walkthrough.mp4"}
        self.assertIn("demo/ video file", ma.problems(names, ""))

    def test_a_video_outside_demo_does_not_count(self):
        names = (complete_names() - {"demo/walkthrough.mp4"}) | {"samples/clip.mp4"}
        self.assertIn("demo/ video file", ma.problems(names, ""))

    def test_pending_numbers_block_the_archive(self):
        found = ma.problems(complete_names(), "\\newcommand{\\FinalLocated}{pending}")
        self.assertEqual(len(found), 1)
        self.assertIn("pending", found[0])

    def test_the_name_and_limit_are_stage_5(self):
        self.assertEqual(ma.NAME, "CV_Team00_Stage5.zip")
        self.assertEqual(ma.MAX_MB, 250)
        self.assertIn("samples", ma.FOLDERS)
        self.assertIn("demo", ma.FOLDERS)


if __name__ == "__main__":
    unittest.main()
