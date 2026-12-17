# Fingerprint Enhancement and Matching on SOCOFing

MSCS821: Image Processing and Pattern Recognition
Team: Abrar Al-Harbi and Alhanouf

This project tests whether image enhancement helps fingerprint matching when the fingerprint is damaged.
Matching is done with real feature matching (SIFT + RANSAC), and the result is measured with Rank-1 accuracy.

## 1. Pipeline

gray image -> Gaussian filter (3x3, sigma 0.8) -> segmentation (find the fingerprint area) -> normalisation (mean 128, std 64) -> enlarge 2 times (bicubic) -> enhancement -> SIFT (at most 300 keypoints) -> ratio test (0.75) -> RANSAC (3 pixels, top 10 references) -> Rank-1

Six enhancement methods are compared: Original (none), CLAHE, Gabor, Bilateral + CLAHE, Band-pass + CLAHE, Median + CLAHE.

## 2. Files

| File | What it does |
|---|---|
| `lib.py` | Pre-processing, segmentation, the enhancement methods, SIFT and RANSAC matching |
| `run_all.py` | Main run: split the people, extract features, match, save the results |
| `light_summary.py` | Rank-1, Wilson 95% interval and exact McNemar tests from the result files |
| `quality_auc_light.py` | Extra analysis: does the query quality predict a correct match? |
| `quality_classifier.py` | Extra analysis: success prediction from quality (Logistic Regression) |
| `visual_analysis.py` | Figures: before/after, ridge direction maps, keypoints |
| `match_visual.py` | Figure: match lines between a query and its reference |
| `angular_error.py` | Extra analysis: ridge-direction error of each method |
| `minutiae_match.py` | Extra experiment: SIFT shortlist + minutiae matching |
| `prf_metrics.py` | Accuracy, Precision, Recall and F1 from the saved matching results |
| `demo.py` | Live demo: one damaged fingerprint, matched with Original and Bilateral + CLAHE |
| `Fingerprint_Live_Demo.ipynb` | Google Colab notebook: the live demo with an interface (choose a damaged fingerprint and press Match) |
| `run_demo.bat` | Windows: double-click to install the packages and run the demo from the demo package |
| `requirements.txt` | Python packages |

## 3. Setup

Requirements:
- Python 3.10 to 3.12 (we used Google Colab). Newer Python versions may not have ready packages for scikit-image.
- numpy, pandas, opencv-python, scikit-image, scikit-learn, matplotlib

```
pip install -r requirements.txt
```

SIFT is part of OpenCV (`cv2.SIFT_create`).

## 4. Data

Dataset: SOCOFing (Shehu et al., 2018). Free for research:
https://www.kaggle.com/ruizgara/socofing

We use 200 persons (10 fingers each, one clean image per finger) and their altered images.
Put the data in one folder that contains `Real` and `Altered`.
The persons are split once, by person, with seed 42: 60 for validation and 140 for testing.

## 5. How to run (Google Colab)

Set the folders:

```
CODE_DIR = "/content/code"     # folder with lib.py and run_all.py
DATA_ROOT = "/content/data"    # folder with Real and Altered
OUT = "/content/out_light"     # results folder
```

Run the main experiment (Light damage level, test group):

```
!python {CODE_DIR}/run_all.py --data {DATA_ROOT} --out {OUT} --n 200 --deg-scale 0.5 --val-hard 20 --test-hard 1200 --val-std 20 --test-std 20 --steps split,extract,match --budget 18000
```

Notes:
- `--deg-scale 0.5` gives the Light level. `--deg-scale 1.0` gives the Hard level.
- The matching takes several hours. If it stops, run the same command again: it continues where it stopped.

Show the results (Rank-1, 95% interval, McNemar tests):

```
!python {CODE_DIR}/light_summary.py --out {OUT} --methods original clahe gabor bilat_clahe
```

Extra analysis:

```
!python {CODE_DIR}/quality_auc_light.py --out {OUT}
!python {CODE_DIR}/visual_analysis.py --data {DATA_ROOT} --out {OUT}
```

Live demo (one damaged fingerprint, compared with a small gallery):

```
!python {CODE_DIR}/demo.py --data {DATA_ROOT} --code {CODE_DIR}
```

The figure is saved to `/content/demo.png`. Use `--seed 7` for another example and `--deg-scale 1.0` for stronger damage.

Figure styles (`--style`): `lines` (default, blue match lines), `clean` (3 panels with an alignment overlay), `paper` (report figure with blue and red lines, saved as PNG at 300 dpi and as PDF). Add `--show-rejected` to also draw the rejected matches in the `lines` style.

Live demo with an interface: open `Fingerprint_Live_Demo.ipynb` in Google Colab and run the three code cells one by one (Shift+Enter).

Accuracy, Precision, Recall and F1 (Bilateral + CLAHE, Hard level, test group, first 600 queries):

```
!python {CODE_DIR}/minutiae_match.py run --data {DATA_ROOT} --code {CODE_DIR} --out {OUT_SEG} --proto hard --split test --limit 600 --methods bilat_clahe --budget 9000
!python {CODE_DIR}/prf_metrics.py --out {OUT_SEG} --proto hard --split test --limit 600 --methods bilat_clahe
```

`OUT_SEG` is the results folder of the Hard run with segmentation. With one answer per query, Rank-1 is equal to accuracy and to micro Precision, Recall and F1.

## 6. Output

Each method writes `res/<method>_hard_test.csv`. It has one row per query (`qi`) and a `correct` column (1 = the right finger was found).

## 7. Main result (Light level, test group, 1,200 queries)

| Method | Rank-1 (%) |
|---|---|
| Bilateral + CLAHE | 88.5 |
| Median + CLAHE | 88.3 |
| Original | 74.8 |
| Gabor | 74.8 |
| CLAHE | 69.4 |
| Band-pass + CLAHE | 68.2 |

## 8. Notes

- All settings were chosen on the validation group. The test group was run once.
- Bilateral + CLAHE and Median + CLAHE do not differ (p = 0.911).
- The quality and ridge-direction analyses are extra analyses. They are not accuracy results.
