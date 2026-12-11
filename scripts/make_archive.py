import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NAME = "CV_Team00_Stage3.zip"
FILES = ["README.md", "requirements.txt", "environment.txt"]
FOLDERS = ["src", "notebooks", "colab", "tests", "scripts", "models", "results", "report"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints", ".venv", ".git", ".vscode"}
SKIP_SUFFIXES = {".pyc", ".pkl", ".zip", ".aux", ".log", ".out", ".synctex.gz", ".fls", ".fdb_latexmk", ".bbl", ".blg"}
REQUIRED = [
    "README.md",
    "requirements.txt",
    "environment.txt",
    "src/plate_evalscnd.py",
    "src/cascade_data.py",
    "src/detector.py",
    "src/features.py",
    "src/recheck.py",
    "notebooks/04_baseline_validation.ipynb",
    "notebooks/05_box_recheck_v2.ipynb",
    "colab/train_cascades.ipynb",
    "models/cascade_wide.xml",
    "models/cascade_square.xml",
    "results/manifest.csv",
    "results/verify/verify_report.txt",
    "results/baseline/settings.json",
    "results/baseline/report/results_table.csv",
    "results/recheck/recheck_summary.json",
    "results/recheck/unit_tests.txt",
]
BIG_MB = 20


def wanted(path):
    return not (SKIP_PARTS & set(path.parts)) and path.suffix not in SKIP_SUFFIXES and path.name != ".gitkeep"


def collect():
    found = [REPO / name for name in FILES if (REPO / name).exists()]
    for folder in FOLDERS:
        found += [p for p in sorted((REPO / folder).rglob("*")) if p.is_file() and wanted(p.relative_to(REPO))]
    report = REPO / "report"
    return found, report


def main():
    found, report = collect()
    names = {p.relative_to(REPO).as_posix() for p in found}
    missing = [name for name in REQUIRED if name not in names]
    pdfs = [n for n in names if n.startswith("report/") and n.endswith(".pdf")]
    tex = [n for n in names if n.startswith("report/") and n.endswith(".tex")]
    if not pdfs:
        missing.append("report/*.pdf")
    if not tex:
        missing.append("report/*.tex")
    if missing:
        print("MISSING, the archive was not written:")
        for name in missing:
            print("  ", name)
        sys.exit(1)
    target = REPO / NAME
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in found:
            archive.write(path, path.relative_to(REPO).as_posix())
    total = target.stat().st_size / 1e6
    print(len(found), "files,", round(total, 1), "MB ->", target)
    for path in found:
        size = path.stat().st_size / 1e6
        if size > BIG_MB:
            print("large file:", path.relative_to(REPO), round(size, 1), "MB")
    forbidden = [n for n in names if n.startswith(("data/", "outputs/", ".venv/"))]
    assert not forbidden, forbidden


if __name__ == "__main__":
    main()
