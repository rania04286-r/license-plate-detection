# Team guide

For Laya, Alma, Asmaa and Rania. Computer Vision 1905322, Team 00. This page tells you how to join the repository, how to save your own work under your own name, and which settings we all use.

Repository: https://github.com/rania04286-r/license-plate-detection

## 1. One-time setup

You need Git, Python 3.11 to 3.13 and VS Code. Do these steps once.

1. **Accept the invitation.** Rania invites you on GitHub. Open the email from GitHub and click Accept.
2. **Download the project.** Open a terminal (PowerShell) and run:
   ```
   cd C:\dev
   git clone https://github.com/rania04286-r/license-plate-detection.git
   cd license-plate-detection
   ```
3. **Tell Git who you are.** Use your own GitHub username and the email of your GitHub account. This is what makes your commits show your name.
   ```
   git config user.name "YOUR_GITHUB_USERNAME"
   git config user.email "THE_EMAIL_OF_YOUR_GITHUB_ACCOUNT"
   ```
4. **Install the libraries.**
   ```
   py -m venv .venv
   .\.venv\Scripts\python -m pip install -r requirements.txt
   ```
5. **Get the dataset.** The pictures are too big for GitHub. Ask Rania for the dataset zip link, or download version 12 of the License Plate Recognition dataset from Roboflow Universe in Pascal VOC format. Put the files so that these three folders exist: `data\raw\train`, `data\raw\valid`, `data\raw\test`.
6. **Check that everything works.**
   ```
   .\.venv\Scripts\python -m unittest discover tests
   ```
   The last lines must say `OK`.
7. **Open the folder in VS Code.** When you open a notebook, click Select Kernel and choose the `.venv` one.

## 2. Work on your own branch

A branch is your own copy of the work. Nobody else's files change while you work on it.

```
git checkout -b yourname/topic
```

Use the branch name from the table in section 5. Then repeat this loop as you work:

```
git add path\to\your\file.py
git commit -m "Add a short sentence that says what you did"
git push -u origin yourname/topic
```

The `-u` part is only needed the first time. Later you can just type `git push`.

Commit often, one idea per commit. Add only your own files by name. Never use `git add .`

**When you are done:** open the repository on GitHub. A yellow bar says "Compare & pull request". Click it, then "Create pull request". Rania clicks "Merge". Your commits then appear in the main history under your name.

**To get the newest work of the others:**
```
git checkout main
git pull
git checkout yourname/topic
git merge main
```

## 3. Rules

| Rule | Why |
|---|---|
| Add new files for your work. Do not edit files you did not write. | Two people editing one file causes clashes. |
| Never commit `data`, `outputs`, `.venv` or zip files. | Too big. The `.gitignore` already blocks them. |
| Never change `results/manifest.csv`, `src/groups.py` or `src/plate_evalscnd.py` without asking Rania. | Everyone's numbers depend on them. |
| Never run anything on the test split. | It stays locked until Stage 5. The code raises an error if you try. |
| Write tests for your code and run them before you push. | We show them as evidence. |
| Commit messages start with a verb: "Add", "Fix", "Update". | Easy to read. |

## 4. Settings everybody uses

If your work needs one of these, use exactly this value.

| Item | Value |
|---|---|
| Random seed | 42, everywhere |
| Train, validation, test | Only from `results/manifest.csv`, column `split` (`train`, `val`, `test`). Never split again. |
| Validation halves | Column `val_half`: `tune` to choose settings, `hold` to report results |
| Test split | Locked until Stage 5. Never pass `allow_test=True`. |
| Training data | Train split only. Augment only the train split. |
| Match rule | A detection is correct when IoU with a reference box is at least 0.5 |
| Merging boxes (NMS) | IoU 0.3 |
| Main metric | F1. Also report precision and recall. |
| Confidence interval | 95 percent bootstrap, 1,000 resamples, seed 42, over whole groups (`groups=ev.group_map(manifest)`) |
| Evaluation code | `src/plate_evalscnd.py`, imported as `ev`. Do not write your own scorer. |
| Box format | `[x1, y1, x2, y2]` in pixels of the original picture. x goes right, y goes down. |
| Detector function | `detector(image_bgr)` returns a list of `[x1, y1, x2, y2, score]` in original pixels |
| Preparing a picture | Grey, longer side 640 pixels, histogram equalisation (`src/preprocess.py`) |
| Cascades | Two: `wide` window 52 by 16 (box width divided by height from 2.2 to 7.0) and `square` window 32 by 24 (from 0.7 to 2.2) |
| Cascade search settings | `scaleFactor` 1.1 or 1.2, `minNeighbors` 2, 3 or 5. Chosen on `tune`, reported on `hold`. |
| Re-check features | 841 numbers per box: HOG 756, LBP histogram 80, shape 5 |
| Folders | `results` (small evidence, saved to Git), `models` (small, saved), `outputs` (big, not saved), `report` |
| Code style | No comments, no docstrings, no long dashes. Small functions. |
| Every number in the report | Must come from a file in `results` and be repeatable from the code, the manifest and these settings |

## 5. Who builds what in Stage 3

These are starter tasks taken from our Stage 2 plan. Each one uses new files, so there are no clashes. You may change the idea, but keep it your own and keep it in new files.

| Who | Branch | New files | What to build | Stage 4 experiment it prepares |
|---|---|---|---|---|
| Alma | `alma/evaluation-tests` | `tests/test_evaluation.py` | Tests for `src/plate_evalscnd.py`: IoU, NMS, counting correct, missed and false boxes, F1, same bootstrap result with the same seed, and the test-split lock raising an error | Score threshold and NMS sweeps |
| Laya | `laya/preprocessing-options` | `src/preprocess_options.py`, `tests/test_preprocess_options.py`, `notebooks/07_laya_preprocessing.ipynb` | Functions with the same inputs and outputs as `to_working` in `src/preprocess.py`, with a choice of contrast (none, histogram equalisation, CLAHE) and working size as a parameter. A notebook that shows the options on 6 pictures. | Working size and contrast options |
| Asmaa | `asmaa/robustness-and-failures` | `src/robustness.py`, `tests/test_robustness.py`, `notebooks/08_asmaa_failures.ipynb` | `dim(image, factor)` and `blur(image, size)`, a helper that wraps a detector so it sees the changed picture, and a notebook that shows missed and wrong boxes with their scores | Robustness and failure analysis |
| Rania | `main` | `src/features.py`, `src/recheck.py`, notebook 05 | HOG re-check v2 (already written) | HOG features, refinement on and off |

Already on `main` (do not claim these as your own): the data audit, grouping, split and manifest, the evaluation module, the two-cascade baseline, the re-check v2.

To see a working example, read `src/detector.py` and `notebooks/04_baseline_validation.ipynb`.

## 6. Your individual file

Each member uploads their own note. It is separate from the team archive and is not inside the zip.

| Member | Student number | File name |
|---|---|---|
| Rania | 0228867 | `CV_0228867_Stage3.pdf` |
| Laya | 0231137 | `CV_0231137_Stage3.pdf` |
| Alma | 0226424 | `CV_0226424_Stage3.pdf` |
| Asmaa | 0221896 | `CV_0221896_Stage3.pdf` |

How the document must look:

| Item | What to do |
|---|---|
| Header | Your full name, your student number, CV Team 00, Computer Vision 1905322, Stage 3. The template below already has this. |
| Format | A PDF made in LaTeX, because the course asks for all written work from Stage 2 in LaTeX. Open `notes/individual_note_template.tex`, paste it into a new blank Overleaf project, fill it in and download the PDF. Do not change the layout. |
| Length | 150 to 200 words in the text under the header. Count them before you upload. |
| Spelling | British spelling, in full sentences. |
| Upload | On the e-learning page, as its own file, by Saturday 18:00. |

The text answers three questions:

1. What did you build? Name the files.
2. Which commits are yours? Copy the short codes from `git log --oneline`.
3. How do you know it works? Name your tests and what they showed.

If an AI tool helped, add one sentence, for example: Claude, an AI tool, helped in the development of the code. If you used none, say so.

## 7. Deadlines

| When | What |
|---|---|
| Saturday 12 December, 13:00 | Your branch is pushed and your pull request is open |
| Saturday 15:00 | Rania has merged everything |
| Saturday 18:00 | Everyone has uploaded their own PDF. Rania uploads the team archive. |

The official deadline is Saturday 23:59. The earlier times leave room for problems.
