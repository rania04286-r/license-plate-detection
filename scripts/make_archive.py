import fnmatch
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NAME = "CV_Team00_Stage5.zip"
MAX_MB = 250
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
FILES = ["README.md", "requirements.txt", "environment.txt"]
FOLDERS = ["src", "notebooks", "colab", "tests", "scripts", "models", "results", "report", "samples", "demo"]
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
    "src/plate_finder.py",
    "src/plate_pipeline.py",
    "src/plate_type.py",
    "src/predict_plate.py",
    "src/scorer_groups.py",
    "src/fast_finder.py",
    "scripts/final_evaluation.py",
    "scripts/build_baseline_classifier.py",
    "scripts/check_samples.py",
    "scripts/make_report_numbers.py",
    "scripts/make_report_figures.py",
    "samples/README.md",
    "samples/expected/predictions.csv",
    "notebooks/04_baseline_validation.ipynb",
    "notebooks/05_box_recheck_v2.ipynb",
    "notebooks/11_plate_type_stage4.ipynb",
    "notebooks/13_plate_pipeline.ipynb",
    "notebooks/15_rania_plate_scorer.ipynb",
    "colab/train_cascades.ipynb",
    "models/cascade_wide.xml",
    "models/cascade_square.xml",
    "models/plate_type/system.json",
    "models/plate_type/plate_scorer.joblib",
    "models/plate_type/type_classifier.joblib",
    "models/plate_type/baseline_classifier.joblib",
    "results/stage5/final_test/summary.csv",
    "results/stage5/final_test/settings.json",
    "results/stage5/final_test/paired_changes.csv",
    "results/stage5/final_test/per_image.csv",
    "results/stage5/final_test/confusion.csv",
    "report/test_numbers.tex",
    "report/test_tables.tex",
    "results/manifest.csv",
    "results/verify/verify_report.txt",
    "results/baseline/settings.json",
    "results/baseline/report/results_table.csv",
    "results/recheck/recheck_summary.json",
    "results/recheck/unit_tests.txt",
    "results/stage4/plate_pipeline/summary.csv",
    "results/stage4/plate_pipeline/settings.json",
    "results/stage4/rania_scorer_ablation/hold_results.csv",
    "results/stage4/rania_scorer_ablation/settings.json",
    "results/stage4/alma_fast_finder/summary.csv",
    "results/stage4/alma_fast_finder/settings.json",
]
REQUIRED_MATCHING = [
    "notebooks/14_*.ipynb",
    "notebooks/16_*.ipynb",
    "results/stage4/*/settings.json",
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


def problems(names, numbers_text):
    missing = [name for name in REQUIRED if name not in names]
    missing += [pattern for pattern in REQUIRED_MATCHING if not fnmatch.filter(names, pattern)]
    pdfs = [n for n in names if n.startswith("report/") and n.endswith(".pdf")]
    tex = [n for n in names if n.startswith("report/") and n.endswith(".tex")]
    videos = [n for n in names if n.startswith("demo/") and Path(n).suffix.lower() in VIDEO_SUFFIXES]
    if not pdfs:
        missing.append("report/*.pdf")
    if not tex:
        missing.append("report/*.tex")
    if not videos:
        missing.append("demo/ video file")
    if "pending" in numbers_text:
        missing.append("report/test_numbers.tex still says pending, run make_report_numbers.py after the test run")
    return missing


def main():
    found, report = collect()
    names = {p.relative_to(REPO).as_posix() for p in found}
    numbers = REPO / "report" / "test_numbers.tex"
    missing = problems(names, numbers.read_text(encoding="utf-8") if numbers.exists() else "")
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
    if total >= MAX_MB:
        target.unlink()
        print(f"TOO BIG: the platform allows {MAX_MB} MB, the archive was deleted. Make the video smaller.")
        sys.exit(1)
    for path in found:
        size = path.stat().st_size / 1e6
        if size > BIG_MB:
            print("large file:", path.relative_to(REPO), round(size, 1), "MB")
    forbidden = [n for n in names if n.startswith(("data/", "outputs/", ".venv/"))]
    assert not forbidden, forbidden


if __name__ == "__main__":
    main()
