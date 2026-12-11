import platform
import sys
import time
from importlib import metadata
from pathlib import Path

PACKAGES = [
    "numpy", "pandas", "scipy", "scikit-learn", "scikit-image", "matplotlib", "pillow",
    "tqdm", "joblib", "opencv-python", "ipykernel",
]


def version_of(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def main():
    lines = [
        "Environment used for the results in this archive",
        f"date: {time.strftime('%Y-%m-%d')}",
        f"python: {platform.python_version()}",
        f"system: {platform.platform()}",
        f"processor: {platform.processor() or platform.machine()}",
        "",
        "packages:",
    ]
    lines += [f"  {name}=={version_of(name)}" for name in PACKAGES]
    lines += [
        "",
        "cascade training (Google Colab):",
        "  OpenCV 3.4.20 built from source, tool opencv_traincascade",
        "  see colab/train_cascades.ipynb",
        "",
        "install:",
        "  python -m venv .venv",
        "  .venv\\Scripts\\python -m pip install -r requirements.txt",
    ]
    target = Path(__file__).resolve().parent.parent / "environment.txt"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("written", target)


if __name__ == "__main__":
    main()
