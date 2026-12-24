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
| Plate types | `car`, `motorbike`, `military`, `diplomatic`, `foreign`, from the file name prefixes (`pt.category_of`) |
| Plate type table | `pt.plate_table(manifest)`, then `pt.take(table, "train" / "tune" / "hold")`. One row per photo, its largest plate. |
| Plate type system | `finder, classifier = predict_plate.load_system()`. Run it with `pp.run_pipeline(hold, manifest, config.DATA, finder, classifier)`. |
| Plate type metrics | Share of photos located (IoU at least 0.5), accuracy, macro F1 over 5 types and over 4 (`without="diplomatic"`), paired change with `pt.paired_change` |
| Folders | `results` (small evidence, saved to Git), `models` (small, saved), `outputs` (big, not saved), `report` |
| Code style | No comments, no docstrings, no long dashes. Small functions. |
| Every number in the report | Must come from a file in `results` and be repeatable from the code, the manifest and these settings |

## 5. Who builds what in Stage 4

The system now finds the plate and names its type. Everyone works on the trained system in `models/plate_type` (no need to rerun notebooks 11 or 13), tunes nothing on `hold`, and uses their own branch and pull request.

| Who | New files | What to do |
|---|---|---|
| Laya | `notebooks/11_plate_type_stage4.ipynb`, `12_laya_plate_preparation.ipynb`, `13_plate_pipeline.ipynb`, `src/plate_finder.py`, `src/plate_pipeline.py`, `src/plate_type.py`, `src/predict_plate.py`, `src/working_size.py` | Plate type classifier, the new plate finder and the full system (already merged) |
| Asmaa | `notebooks/14_asmaa_*.ipynb`, `results/stage4/asmaa_*` | Failure analysis of the 54 wrong photos and two robustness checks (blur, dimming) on the full system |
| Rania | `notebooks/15_rania_plate_scorer.ipynb`, `src/scorer_groups.py`, `results/stage4/rania_scorer_ablation` | Ablation of the plate scorer: one feature group left out at a time |
| Alma | `notebooks/16_alma_*.ipynb`, `results/stage4/alma_*` | A faster plate finder |

## 6. Your individual file

Each member uploads their own note. It is separate from the team archive and is not inside the zip.

| Member | Student number | File name |
|---|---|---|
| Rania | 0228867 | `CV_0228867_Stage4.pdf` |
| Laya | 0231137 | `CV_0231137_Stage4.pdf` |
| Alma | 0226424 | `CV_0226424_Stage4.pdf` |
| Asmaa | 0221896 | `CV_0221896_Stage4.pdf` |

How the document must look:

| Item | What to do |
|---|---|
| Header | Your full name, your student number, CV Team 00, Computer Vision 1905322, Stage 4. The template below already has this. |
| Format | A PDF made in LaTeX. Open `notes/individual_note_template.tex`, paste it into a new blank Overleaf project, fill it in and download the PDF. Do not change the layout. |
| Length | 150 to 200 words in the text under the header. Count them before you upload. |
| Spelling | British spelling, in full sentences. |
| Upload | On the e-learning page, as its own file, on Thursday 24 December at the latest. |

The text answers three questions:

1. Which controlled investigation did you carry out, and what changed between the runs?
2. Which notebook, settings file and result files hold the output? Copy the short commit codes from `git log --oneline`.
3. What does the result mean, including a result that found no improvement?

## 7. Deadlines

The team deadline is **Thursday 24 December 2026**.

| Step | Who | What |
|---|---|---|
| 1 | Each member | Push your branch and open your pull request as early as you can. |
| 2 | Rania | Merges all pull requests with "Create a merge commit". |
| 3 | Each member | Uploads their own PDF. Rania uploads the team archive. |

## 8. Stage 5: what each member does

The system is frozen and the test photos are used once, by Rania, on her laptop. Nobody opens the test photos, changes `src` or `models`, or runs `--part test`. Everyone else works on their own branch and pull request.

| Item | Who | File and what to do |
|---|---|---|
| Code review | Each member | One written review of another member's code, saved as `results/reviews/review_<reviewer>_of_<author>.md`, 5 to 8 sentences: which files you read, one thing you found or checked, what the author changed or answered. Pairs from the Stage 2 plan: Rania reviews Alma, Alma reviews Asmaa, Asmaa reviews Laya, Laya reviews Rania. |
| Final statement | Each member | `CV_StudentID_Stage5.pdf` in LaTeX from `notes/final_statement_template.tex`, one page at most, five short paragraphs filled in as the template says. Write it yourself. It goes on the e-learning page as its own file and is not inside the team zip. |
| Demonstration video | All four | 4 to 5 minutes, screen recorded: the input, running the system, representative outputs, one limitation. Each member speaks and explains one technical part. Suggested split: Laya the finder and classifier, Asmaa failures and robustness, Rania the evaluation protocol and final results, Alma speed and the faster finder. |
| Team zip | Rania | `python scripts\make_archive.py` after the test run, the final report PDF and the video in `demo` |

| Member | Student number | Statement file name |
|---|---|---|
| Rania | 0228867 | `CV_0228867_Stage5.pdf` |
| Laya | 0231137 | `CV_0231137_Stage5.pdf` |
| Alma | 0226424 | `CV_0226424_Stage5.pdf` |
| Asmaa | 0221896 | `CV_0221896_Stage5.pdf` |

The video must be small enough that the whole zip stays under 250 MB (the zip is about 84 MB without it, so keep the video under about 100 MB). The Stage 5 deadline is Tuesday 5 January 2027, 23:59.
