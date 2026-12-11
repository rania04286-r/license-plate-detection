# Licence plate detection

Course project for Computer Vision (1905322), University of Jordan, first semester 2026-2027, CV Team 00.

The task is to find licence plates in photographs (one box per plate, with a score). The baseline is a pair of OpenCV LBP cascades. The planned improvement re-checks the cascade's boxes with HOG and LBP histogram features and refines their edges.

## Layout

| Folder | Content |
|---|---|
| `src` | Python modules used by the notebooks |
| `notebooks` | Numbered notebooks, run in order |
| `colab` | The Google Colab notebook that trains the cascades |
| `tests` | Automatic tests (`python -m unittest discover tests`) |
| `scripts` | Environment record, number checks and archive builder |
| `models` | Trained cascades and the re-check model |
| `results` | Manifest and the evidence produced by the notebooks |
| `report` | Stage 3 report (LaTeX source and PDF) |
| `data`, `outputs` | Dataset and large intermediate files (not tracked) |

## Setup

```
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Place the Roboflow Pascal VOC export (version 12) in `data/raw`, so that `data/raw/train`, `data/raw/valid` and `data/raw/test` exist. Exact package versions are in `environment.txt`.

## Order of work

| Step | File | Result |
|---|---|---|
| 1 | `notebooks/00_first_look.ipynb` | First look at the data |
| 2 | `notebooks/01_data_inspection.ipynb` | Quality checks, exclusions and corrections in `results/audit` |
| 3 | `notebooks/02_groups_and_split.ipynb` | Groups, split and `results/manifest.csv` |
| 3b | `scripts/verify_claims.py` | Checks the Stage 2 numbers and the leakage again, in `results/verify` |
| 4 | `notebooks/03_cascade_training_data.ipynb` | Positives and negatives for the cascades |
| 5 | `colab/train_cascades.ipynb` | `models/cascade_wide.xml` and `models/cascade_square.xml` |
| 6 | `notebooks/04_baseline_validation.ipynb` | Baseline results on validation images in `results/baseline` |
| 7 | `notebooks/05_box_recheck_v2.ipynb` | Box re-check v2 development check in `results/recheck` |

The test split is locked in `src/plate_evalscnd.py` and is not used before Stage 5.

## Assistance statement

The code in this repository was written with the help of a generative AI assistant (Claude, Anthropic). Rania Qasem Ali Abu Al-Samen ran the code, checked its outputs and committed it. Every reported number can be traced to the notebooks, `results/manifest.csv` and the settings files in `results`.

## Reused material

| Item | Source | Use |
|---|---|---|
| Dataset | License Plate Recognition v12, Roboflow Universe Projects, CC BY 4.0 | Images and plate boxes |
| OpenCV | opencv.org, Apache 2.0 | Cascade training tools and `CascadeClassifier` |
| scikit-image, scikit-learn, NumPy, pandas, SciPy, Matplotlib | PyPI | Features, models, tables, figures |

No pretrained models are used. Both cascades and the re-check model are trained on the train split only.
