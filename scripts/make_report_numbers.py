import argparse
import datetime
import json
import re
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
DEFAULT_FOLDER = ROOT / "results" / "stage5" / "final_test"
SYSTEMS = {"Base": "Stage 3 detector (baseline)", "Final": "final system"}
SHOWN = {"Stage 3 detector (baseline)": "Baseline", "final system": "Final system"}
COLUMNS = {
    "share_located": "Located",
    "share_with_a_box": "WithBox",
    "accuracy": "Accuracy",
    "macro_f1": "MacroFive",
    "macro_f1_ci_low": "MacroFiveLow",
    "macro_f1_ci_high": "MacroFiveHigh",
    "macro_f1_4": "MacroFour",
    "macro_f1_4_ci_low": "MacroFourLow",
    "macro_f1_4_ci_high": "MacroFourHigh",
    "located_and_right_type": "LocatedRight",
    "box_precision": "BoxPrecision",
    "box_recall": "BoxRecall",
    "box_f1": "BoxF",
    "box_f1_ci_low": "BoxFLow",
    "box_f1_ci_high": "BoxFHigh",
}
CHANGES = {
    "macro F1, 5 classes": "MacroFive",
    "macro F1, 4 classes": "MacroFour",
    "share located": "Located",
    "accuracy": "Accuracy",
    "located and right type": "LocatedRight",
    "box F1": "BoxF",
}
CLASSES = ("car", "motorbike", "military", "diplomatic", "foreign")
PENDING = "pending"


def number(value, digits=3):
    return f"{float(value):.{digits}f}"


def long_date(text):
    try:
        day = datetime.date.fromisoformat(str(text))
    except ValueError:
        return str(text)
    return f"{day.day} {day.strftime('%B %Y')}"


def signed(value, digits=3):
    text = number(value, digits)
    return "$-$" + text[1:] if text.startswith("-") else text


def tex(text):
    text = str(text)
    for char in "&%#_":
        text = text.replace(char, "\\" + char)
    return text


def load(folder):
    folder = Path(folder)
    return {
        "summary": pd.read_csv(folder / "summary.csv").set_index("method"),
        "changes": pd.read_csv(folder / "paired_changes.csv").set_index("measure"),
        "per_class": pd.read_csv(folder / "per_class.csv"),
        "located": pd.read_csv(folder / "located_by_class.csv").set_index("true"),
        "confusion": pd.read_csv(folder / "confusion.csv", index_col=0),
        "per_image": pd.read_csv(folder / "per_image.csv"),
        "settings": json.loads((folder / "settings.json").read_text()),
    }


def test_count():
    record = ROOT / "results" / "recheck" / "unit_tests.txt"
    found = re.search(r"Ran (\d+) tests", record.read_text(encoding="utf-8")) if record.exists() else None
    return found.group(1) if found else PENDING


def macro_values(data):
    values = {}
    if data is None:
        for prefix in SYSTEMS:
            for suffix in COLUMNS.values():
                values[prefix + suffix] = PENDING
            values[prefix + "Ms"] = PENDING
        values["FinalWrong"] = values["FinalNotLocated"] = values["FinalLocatedWrong"] = PENDING
        for suffix in CHANGES.values():
            for tail in ("", "Low", "High", "Excludes"):
                values["Change" + suffix + tail] = PENDING
        for name in ("EvalPhotos", "EvalGroups", "EvalDevice", "EvalPython", "EvalOpencv", "EvalDate", "FrozenCommit"):
            values[name] = PENDING
        values["EvalPart"] = "test"
        values["EvalPartText"] = "test photos"
        values["TestCount"] = test_count()
        return values
    summary, changes, settings, table = data["summary"], data["changes"], data["settings"], data["per_image"]
    for prefix, system in SYSTEMS.items():
        for column, suffix in COLUMNS.items():
            values[prefix + suffix] = number(summary.loc[system, column])
        values[prefix + "Ms"] = number(summary.loc[system, "ms_per_image"], 1)
    final = table
    wrong = final["true"] != final["predicted"]
    values["FinalWrong"] = str(int(wrong.sum()))
    values["FinalNotLocated"] = str(int((~final["located"]).sum()))
    values["FinalLocatedWrong"] = str(int((final["located"] & wrong).sum()))
    for measure, suffix in CHANGES.items():
        row = changes.loc[measure]
        values["Change" + suffix] = signed(row["change"])
        values["Change" + suffix + "Low"] = signed(row["ci_low"])
        values["Change" + suffix + "High"] = signed(row["ci_high"])
        values["Change" + suffix + "Excludes"] = "excludes zero" if bool(row["excludes_zero"]) else "includes zero"
    values["EvalPhotos"] = f"{int(settings['photos']):,}".replace(",", "{,}")
    values["EvalGroups"] = f"{int(settings['groups']):,}".replace(",", "{,}")
    values["EvalDevice"] = tex(settings["device"])
    values["EvalPython"] = tex(settings["python"])
    values["EvalOpencv"] = tex(settings["opencv"])
    values["EvalDate"] = tex(long_date(settings["date"]))
    values["FrozenCommit"] = tex(str(settings["frozen_commit"])[:7]) if settings.get("frozen_commit") else "none"
    values["EvalPart"] = settings["part"]
    values["EvalPartText"] = "test photos" if settings["part"] == "test" else "hold-out photos"
    values["TestCount"] = test_count()
    return values


def macros_file(values):
    lines = [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in values.items()]
    return "\n".join(lines) + "\n"


def with_interval(summary, system, column, low, high):
    if summary is None:
        return PENDING
    row = summary.loc[system]
    return f"{number(row[column])} [{number(row[low])}, {number(row[high])}]"


def results_table(data):
    summary = None if data is None else data["summary"]
    rows = []
    for system in SYSTEMS.values():
        if summary is None:
            cells = [PENDING] * 6
        else:
            row = summary.loc[system]
            cells = [
                number(row["share_located"]),
                number(row["accuracy"]),
                with_interval(summary, system, "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high"),
                with_interval(summary, system, "macro_f1_4", "macro_f1_4_ci_low", "macro_f1_4_ci_high"),
                number(row["located_and_right_type"]),
                number(row["ms_per_image"], 1),
            ]
        rows.append(" & ".join([SHOWN[system]] + cells) + " \\\\")
    return "\n".join(
        [
            "\\begin{table}[htbp]",
            "    \\centering",
            "    \\caption{Final results on the \\EvalPhotos{} \\EvalPartText{}. Located is the share of photos whose chosen box has an IoU of at least 0.5 with an annotated plate; Both right is the share located with the right type; intervals are 95\\% group bootstrap intervals for macro $F_1$; times are milliseconds per photo on the laptop named in Section~\\ref{sec:test}.}",
            "    \\label{tab:testresults}",
            "    \\footnotesize",
            "    \\renewcommand{\\arraystretch}{0.9}",
            "    \\begin{tabularx}{\\textwidth}{@{}Xrrccrr@{}}",
            "        \\toprule",
            "        System & Located & Acc. & Macro $F_1$, 5 types & Macro $F_1$, 4 types & Both right & ms \\\\",
            "        \\midrule",
            *["        " + r for r in rows],
            "        \\bottomrule",
            "    \\end{tabularx}",
            "\\end{table}",
        ]
    )


def box_table(data):
    summary = None if data is None else data["summary"]
    rows = []
    for system in SYSTEMS.values():
        if summary is None:
            cells = [PENDING] * 3
        else:
            row = summary.loc[system]
            cells = [number(row["box_precision"]), number(row["box_recall"]), with_interval(summary, system, "box_f1", "box_f1_ci_low", "box_f1_ci_high")]
        rows.append(" & ".join([SHOWN[system]] + cells) + " \\\\")
    return "\n".join(
        [
            "\\begin{table}[htbp]",
            "    \\centering",
            "    \\caption{Box scores on the \\EvalPhotos{} \\EvalPartText{}. Each photo gets one box; a hit needs an IoU of at least 0.5 with an annotated plate. Precision counts photos with a box, recall counts every annotated plate, so a photo with two plates can find only one.}",
            "    \\label{tab:testbox}",
            "    \\small",
            "    \\renewcommand{\\arraystretch}{0.9}",
            "    \\begin{tabularx}{\\textwidth}{@{}Xccc@{}}",
            "        \\toprule",
            "        System & Precision & Recall & $F_1$ \\\\",
            "        \\midrule",
            *["        " + r for r in rows],
            "        \\bottomrule",
            "    \\end{tabularx}",
            "\\end{table}",
        ]
    )


def changes_table(data):
    rows = []
    for measure, label in (
        ("macro F1, 5 classes", "Macro $F_1$, 5 types"),
        ("macro F1, 4 classes", "Macro $F_1$, 4 types"),
        ("share located", "Share located"),
        ("box F1", "Box $F_1$"),
        ("accuracy", "Accuracy"),
        ("located and right type", "Located and right type"),
    ):
        if data is None:
            cells = [PENDING, PENDING]
        else:
            row = data["changes"].loc[measure]
            cells = [signed(row["change"]), f"[{signed(row['ci_low'])}, {signed(row['ci_high'])}]"]
        rows.append(" & ".join([label] + cells) + " \\\\")
    return "\n".join(
        [
            "\\begin{table}[htbp]",
            "    \\centering",
            "    \\caption{Final system minus baseline on the same \\EvalPartText{}, with 95\\% bootstrap intervals over whole groups (1,000 resamples, seed 42).}",
            "    \\label{tab:testchanges}",
            "    \\small",
            "    \\renewcommand{\\arraystretch}{0.9}",
            "    \\begin{tabularx}{\\textwidth}{@{}Xcc@{}}",
            "        \\toprule",
            "        Measure & Change & 95\\% interval \\\\",
            "        \\midrule",
            *["        " + r for r in rows],
            "        \\bottomrule",
            "    \\end{tabularx}",
            "\\end{table}",
        ]
    )


def classes_table(data):
    rows = []
    for name in CLASSES:
        if data is None:
            cells = [PENDING] * 6
        else:
            per_class = data["per_class"]
            final = per_class[(per_class["system"] == SYSTEMS["Final"]) & (per_class["class"] == name)].iloc[0]
            base = per_class[(per_class["system"] == SYSTEMS["Base"]) & (per_class["class"] == name)].iloc[0]
            located = data["located"].loc[name, SYSTEMS["Final"]]
            cells = [
                str(int(final["plates"])),
                PENDING if pd.isna(located) else number(located),
                number(final["recall"]),
                number(final["f1"]),
                number(base["recall"]),
                number(base["f1"]),
            ]
        rows.append(" & ".join([name.capitalize()] + cells) + " \\\\")
    return "\n".join(
        [
            "\\begin{table}[htbp]",
            "    \\centering",
            "    \\caption{Results by plate type on the \\EvalPartText{}. Located is the share of photos of that type whose box is on the plate (final system); recall and $F_1$ are for the type given to the largest plate of each photo.}",
            "    \\label{tab:testclasses}",
            "    \\small",
            "    \\renewcommand{\\arraystretch}{0.9}",
            "    \\begin{tabularx}{\\textwidth}{@{}Xrrcccc@{}}",
            "        \\toprule",
            "        & & & \\multicolumn{2}{c}{Final system} & \\multicolumn{2}{c}{Baseline} \\\\",
            "        \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
            "        Type & Plates & Located & Recall & $F_1$ & Recall & $F_1$ \\\\",
            "        \\midrule",
            *["        " + r for r in rows],
            "        \\bottomrule",
            "    \\end{tabularx}",
            "\\end{table}",
        ]
    )


def confusion_table(data):
    heads = [*CLASSES, "no plate found"]
    rows = []
    for name in CLASSES:
        if data is None:
            cells = [PENDING] * len(heads)
        else:
            cells = [str(int(data["confusion"].loc[name, head])) if head in data["confusion"].columns else "0" for head in heads] if name in data["confusion"].index else ["0"] * len(heads)
        rows.append(" & ".join([name.capitalize()] + cells) + " \\\\")
    return "\n".join(
        [
            "\\begin{table}[htbp]",
            "    \\centering",
            "    \\caption{Confusion matrix of the final system on the \\EvalPartText{}: rows are the true type, columns the type given.}",
            "    \\label{tab:testconfusion}",
            "    \\small",
            "    \\renewcommand{\\arraystretch}{0.9}",
            "    \\begin{tabularx}{\\textwidth}{@{}Xrrrrrr@{}}",
            "        \\toprule",
            "        True \\textbackslash{} given & Car & Motorbike & Military & Diplomatic & Foreign & No plate \\\\",
            "        \\midrule",
            *["        " + r for r in rows],
            "        \\bottomrule",
            "    \\end{tabularx}",
            "\\end{table}",
        ]
    )


def placeholder_figure(path):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.text(0.5, 0.5, "examples pending until the test run", ha="center", va="center", fontsize=14)
    ax.axis("off")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the report numbers, tables and figure from a final evaluation folder.")
    parser.add_argument("--folder", default=str(DEFAULT_FOLDER))
    parser.add_argument("--pending", action="store_true", help="write empty slots until the test run exists")
    parser.add_argument("--out", default=str(REPORT))
    args = parser.parse_args(argv)

    out = Path(args.out)
    (out / "figs").mkdir(parents=True, exist_ok=True)
    data = None if args.pending else load(args.folder)
    (out / "test_numbers.tex").write_text(macros_file(macro_values(data)), encoding="utf-8")
    tables = [results_table(data), box_table(data), changes_table(data), classes_table(data), confusion_table(data)]
    (out / "test_tables.tex").write_text("\n\n".join(tables) + "\n", encoding="utf-8")
    figure = out / "figs" / "test_examples.png"
    if data is None or not (Path(args.folder) / "examples.png").exists():
        placeholder_figure(figure)
    else:
        shutil.copy2(Path(args.folder) / "examples.png", figure)
    print("report numbers written to", out, "(pending)" if data is None else f"from {args.folder}")


if __name__ == "__main__":
    main()
