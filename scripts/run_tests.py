import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main():
    target = REPO / "results" / "recheck" / "unit_tests.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "src"))
    suite = unittest.defaultTestLoader.discover(str(REPO / "tests"))
    with open(target, "w", encoding="utf-8") as handle:
        result = unittest.TextTestRunner(stream=handle, verbosity=2).run(suite)
    print(target.read_text(encoding="utf-8"))
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
