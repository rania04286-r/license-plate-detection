# Example photos

A few photos from the project dataset, with what the final system says about them, so that the system can be run and checked without the full dataset.

Source: License Plate Recognition, version 12, Roboflow Universe Projects, licence CC BY 4.0. The photos are unchanged copies of dataset files.

Selection: `scripts/make_sample_set.py` takes up to two photos from each of the five plate types out of the hold half of the validation photos (seed 42, one photo per group of near duplicates). No test photo is used. The dataset puts the plate type at the start of each file name, and the `true_type` column comes from that.

## Folders

| Folder | Content |
|---|---|
| `photos` | The input photos |
| `expected` | `predictions.csv` and, for each input photo, a copy with the box and type drawn on it |

`predictions.csv` has one row per photo: `photo`, `true_type`, `type` (what the system says), `box` (x1, y1, x2, y2 in pixels, empty if no plate was found) and `plate_score`.

## Check

```
.\.venv\Scripts\python scripts\check_samples.py
```

The script runs the saved system on `samples/photos` and compares each answer with `expected/predictions.csv`. The type must be equal, each box corner must be within 2 pixels and the plate score within 0.01. The last line says how many photos match. It needs no dataset and takes a few seconds.

The expected type is what the system gives, not always the right answer. Where `type` and `true_type` differ, the system made a mistake on that photo, and the row is kept on purpose.
