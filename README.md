# Licence plate detection and type recognition

Course project for Computer Vision (1905322), University of Jordan, first semester 2026-2027, CV Team 00.

The system finds the licence plate in a photograph and names its type: car (one long row), motorbike (two rows), military (red), diplomatic, or foreign (any plate that is not Vietnamese). The Stage 3 baseline is a pair of OpenCV LBP cascades that find the plate. Stage 4 adds a plate finder (the cascades at two sizes, a search for red areas and a plate scorer) and a type classifier. The earlier box re-check (HOG, LBP and shape numbers) is kept as the detection-only experiments.

Team members: start with [TEAM_GUIDE.md](TEAM_GUIDE.md).

## Layout

| Folder | Content |
|---|---|
| `src` | Python modules used by the notebooks |
| `notebooks` | Numbered notebooks. Numbers 06 and 10 are not used |
| `colab` | The Google Colab notebook that trains the cascades |
| `tests` | Automatic tests (`python -m unittest discover tests`) |
| `scripts` | Environment record, number checks, archive builder and the Stage 5 final evaluation |
| `models` | Trained cascades, the re-check model and the plate type system (`models/plate_type`) |
| `results` | Manifest and the evidence produced by the notebooks (`results/stage4` for Stage 4) |
| `report` | The report (LaTeX source and PDF) |
| `samples` | Example photos with the expected outputs of the system |
| `notes` | LaTeX template for the individual notes |
| `data`, `outputs` | Dataset and large intermediate files (not tracked) |

## Setup

```
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Exact package versions are in `environment.txt`. The dataset is described in the next section. The sample photos in `samples` and the sample check below need no dataset.

## Data

The photographs and plate boxes come from the Roboflow Universe dataset License Plate Recognition, version 12 (https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e). It is published under CC BY 4.0, which allows use and sharing with credit to the authors, and we use it only to train and evaluate the classifiers of this course project. It holds 10,125 photographs. It is not part of the archive, because the brief asks us to leave out large copies of datasets.

To get it, open the address above, choose version 12, download it in the Pascal VOC format (Roboflow may ask for a free account, any account works) and unzip it into `data/raw`, so that `data/raw/train`, `data/raw/valid` and `data/raw/test` exist. To keep it somewhere else, set the environment variable `CV_DATA` to that folder. A correct download gives 10125 for this command:

```
(Get-ChildItem data\raw -Recurse -Filter *.jpg).Count
```

`results/manifest.csv` lists every photograph with its file name, boxes, duplicate group and part (train, validation or test, and for validation photographs the half used for tuning or for hold-out), so the split is the same on every computer. The five plate types come from the file name prefixes, as explained in the report.

## Run the system on your own photos

The trained plate scorer and type classifier are saved in `models/plate_type`, so no notebook has to be run first.

```
.\.venv\Scripts\python src\predict_plate.py path\to\photo.jpg
.\.venv\Scripts\python src\predict_plate.py path\to\folder --out path\to\results
```

For each photo it prints the type, saves the photo with the box and type drawn on it and writes `predictions.csv`. In code:

```
import predict_plate
finder, classifier = predict_plate.load_system()
```

On the laptop of the final test run (Intel64 Family 6, Windows 11, Python 3.13.3) a photo took 0.13 seconds with the final system and 0.02 seconds with the baseline detector, mean of 1,592 photos. Other computers will differ.

Example photos and the answers the system gives for them are in `samples`. This check needs no dataset:

```
.\.venv\Scripts\python scripts\check_samples.py
```

The last line says how many of the photos give the expected type and box. More in `samples/README.md`.

## Order of work

| Step | File | Result |
|---|---|---|
| 1 | `notebooks/00_first_look.ipynb` | First look at the data |
| 2 | `notebooks/01_data_inspection.ipynb` | Quality checks, exclusions and corrections in `results/audit` |
| 3 | `notebooks/02_groups_and_split.ipynb` | Groups, split and `results/manifest.csv` |
| 3b | `scripts/verify_claims.py` | Checks the Stage 2 numbers and the leakage again, in `results/verify` |
| 4 | `notebooks/03_cascade_training_data.ipynb` | Positives and negatives for the cascades |
| 5 | `colab/train_cascades.ipynb` | `models/cascade_wide.xml` and `models/cascade_square.xml` |
| 6 | `notebooks/04_baseline_validation.ipynb` | Baseline detection results in `results/baseline` |
| 7 | `notebooks/05_box_recheck_v2.ipynb` | Box re-check v2 development check in `results/recheck` |
| 8 | `notebooks/07_laya_preprocessing.ipynb`, `notebooks/08_asmaa_failures.ipynb` | Preprocessing options and first failure viewer (Stage 3) |
| 9 | `notebooks/09_rania_ablation.ipynb` | Ablation of the box re-check (HOG, LBP, shape, refinement) in `results/stage4/rania_ablation` |
| 10 | `notebooks/11_plate_type_stage4.ipynb` | Plate type from the annotated plate: baseline, improvement, feature ablation, robustness (Laya) |
| 11 | `notebooks/12_laya_plate_preparation.ipynb` | Margin and contrast before the classifier (Laya) |
| 12 | `notebooks/13_plate_pipeline.ipynb` | The full system and its comparison with the baseline in `results/stage4/plate_pipeline` (Laya) |
| 13 | `notebooks/14_asmaa_full_system_robustness.ipynb` | Failure analysis and robustness checks of the full system (Asmaa) |
| 14 | `notebooks/15_rania_plate_scorer.ipynb` | Which feature groups the plate scorer needs, in `results/stage4/rania_scorer_ablation` (Rania) |
| 15 | `notebooks/16_alma_fast_finder.ipynb` | A faster plate finder that runs the 1,280 pixel scan only when the best score is below 0.50, in `results/stage4/alma_fast_finder` (Alma) |

Notebooks 11, 13, 14 and 15 need the plate type system; 12 and 13 retrain parts of it and take several minutes. Every notebook writes its tables, figures and a `settings.json` to its own folder in `results/stage4`.

Notebook 16 was run on Google Colab. It mounts Google Drive, clones this repository and imports the hold-out predictions and times that were recorded in a separate run (the `settings.json` says so), so it does not run as it stands on a laptop. Its code is `src/fast_finder.py`, which `predict_plate.py` does not use yet, and its tests run with all the others.

The test split is locked in `src/plate_evalscnd.py` and `src/plate_type.py`. Only `scripts/final_evaluation.py` opens it, once, after the freeze (see the next section).

Every reported number can be traced to the notebooks, `results/manifest.csv` and the settings files in `results`.

## Final evaluation (Stage 5)

The final comparison runs the baseline (the Stage 3 detector with the notebook 11 classifier) and the final system on the same photos. It saves the results table, the paired changes with 95% intervals, the confusion matrices, the list of failures, example pictures and a record of the settings and file hashes.

Next to the type scores (accuracy and macro F1) the table has box scores. Each photo gets one box, a hit is a box that overlaps an annotated plate with an IoU of at least 0.5, precision counts photos with a box, and recall counts all annotated plates in the photos, so a photo with two plates can find only one. These box scores are not comparable with the Stage 3 table, which counted every detection.

The baseline classifier is not stored by the notebooks, so it is rebuilt from the training photos with the notebook 11 recipe. It is saved only if its hold confusion matrix equals the one in `results/stage4/plate_type`:

```
.\.venv\Scripts\python scripts\build_baseline_classifier.py
```

A rehearsal on the validation halves (already used, so no test photo is opened) writes to `outputs\stage5_rehearsal`. On the hold half it also checks that every box and type equals the committed Stage 4 results:

```
.\.venv\Scripts\python scripts\final_evaluation.py --part hold
```

The test photos are opened once, after the freeze. The script stops unless the git tag `stage5-freeze` points at the current commit and `src` and `models` have no changes, and it refuses to run a second time. The results go to `results/stage5/final_test`:

```
.\.venv\Scripts\python scripts\final_evaluation.py --part test --final
```

That run was made once on 24 December 2026 at the commit tagged `stage5-freeze` (`c61577b`). Its files are in `results/stage5/final_test`, and `scripts/make_report_numbers.py` turns them into the numbers and tables of the report. Both systems together took about 0.15 seconds per photo there, and the script refuses a second run while `results/stage5/final_test/summary.csv` exists.

## Tests

```
.\.venv\Scripts\python -m unittest discover tests
```

The last lines must say `OK`.

## Changes since Stage 3

Our instructor asked us to extend the project, because finding plates alone solves no practical problem, so the system now names the plate type. The finder was rebuilt for that (a second working size, a red-area search, a plate scorer), the type classifier is new, and the comparison table, ablations, robustness checks and failure cases of Stage 4 are on the new system. The Stage 3 detector is the baseline.

## Reused material

| Item | Source | Use |
|---|---|---|
| Dataset | License Plate Recognition v12, Roboflow Universe Projects, CC BY 4.0 | Images and plate boxes. The five plate types come from the file name prefixes |
| OpenCV | opencv.org, Apache 2.0 | Cascade training tools and `CascadeClassifier` |
| scikit-image, scikit-learn, NumPy, pandas, SciPy, Matplotlib | PyPI | Features, models, tables, figures |
| Grouping idea and earlier box re-check recipe | The team's earlier notebook on Google Drive | The idea of grouping duplicate photos and the first recipe for the box re-check. The code was written again for this repository |

No pretrained models are used. The cascades, the re-check model, the plate scorer and the type classifier are trained on the train split only.
