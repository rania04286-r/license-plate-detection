import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "report" / "figs"
BOXES = (
    ("Photo", "one image,\nany size"),
    ("Candidate boxes", "LBP cascades at 640\nand 1,280 px,\nred areas"),
    ("Plate scorer", "boosting on 875\nnumbers per box"),
    ("Best box", "overlap removal,\nhighest score"),
    ("Type classifier", "crop 96 x 48,\nRBF SVM on 873\nnumbers"),
    ("Output", "one box and\none of five types"),
)
FILL = "#e8eef4"
EDGE = "#3b5b78"


def pipeline_figure(path):
    fig = plt.figure(figsize=(7.4, 1.35))
    ax = fig.add_axes([0, 0, 1, 1])
    width, gap, height = 1.1, 0.16, 1.0
    for i, (title, body) in enumerate(BOXES):
        x = i * (width + gap)
        ax.add_patch(FancyBboxPatch((x, 0), width, height, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=FILL, edgecolor=EDGE, linewidth=1.1))
        ax.text(x + width / 2, 0.78, title, ha="center", va="center", fontsize=7, fontweight="bold", color="#1f2d3a")
        ax.text(x + width / 2, 0.36, body, ha="center", va="center", fontsize=5.9, color="#1f2d3a", linespacing=1.25)
        if i:
            ax.add_patch(FancyArrowPatch((x - gap + 0.01, 0.5), (x - 0.01, 0.5), arrowstyle="-|>", mutation_scale=9, color=EDGE, linewidth=1.1))
    ax.set_xlim(-0.03, len(BOXES) * (width + gap) - gap + 0.03)
    ax.set_ylim(-0.05, 1.05)
    ax.axis("off")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw the figures of the report that are not results.")
    parser.add_argument("--out", default=str(FIGURES))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pipeline_figure(out / "pipeline.png")
    print("figures written to", out)


if __name__ == "__main__":
    main()
