# KEC Offline CAT Marks Scanner

Offline MVC Streamlit application to scan CAT answer-booklet front pages,
review marks, validate the KEC 60-mark structure, and export an Excel workbook.
Processing uses OpenCV, NumPy, local PyMuPDF rendering, HOG features, and
optional scikit-learn SVM (`joblib` models). No cloud API, paid tokens, or
TensorFlow/Keras are used.

## Environment Setup (`.venv` Python 3.12)

Activate the project virtual environment from this directory:

```powershell
.\.venv\Scripts\Activate.ps1
```

If OpenBLAS reports memory allocation errors on Windows multi-core CPUs,
restrict OpenBLAS/OMP threads before launching:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
```

Install dependencies (or use a local wheel cache when offline):

```powershell
python -m pip install -r requirements.txt
# Offline wheel cache:
python -m pip install --no-index --find-links .\wheels -r requirements.txt
```

Launch the app:

```powershell
python -m streamlit run main.py
```

## Offline ML Fallback & Windows Application Control

- The HOG + SVM trainer/classifier requires `scikit-learn` native binaries.
- If Windows Application Control blocks `.venv\Lib\site-packages\sklearn\utils\_isfinite.cp312-win_amd64.pyd`,
  do **not** disable Windows Security or bypass Application Control—an authorized
  administrator must review and allowlist the signed wheel/binary.
- When `scikit-learn` is blocked or no trained model exists yet, the app stays
  operational: no marks or training accuracy are fabricated, Tab 1 and Tab 3
  display a clear status warning, and extracted cells remain marked
  `MANUAL REVIEW REQUIRED` for inline review and Excel export.

## Tabs & Workflow

- **Tab 1 (`Scan & Export Excel`)**: Accepts unlimited `.jpg`, `.jpeg`, `.png`,
  and multi-page `.pdf` files rendered page-by-page locally via PyMuPDF.
  Provides deskewed ROI overlay + isolated HSV red-ink mask previews, inline
  editing, KEC 60-mark validation, and `CAT_Marks_Export.xlsx` download
  (including `Source_File` and `PDF_Page`).
- **Tab 2 (`Slice Boxes for Dataset`)**: Saves raw crops, red-ink masks,
  Written Total crops, ROI previews, and per-sheet JSON manifests under
  `data/cropped_boxes/`.
- **Tab 3 (`Train Local Model`)**: Lets operators inspect and label real masks
  into `data/dataset/digits/<class>/` or `data/dataset/choices/<a-b-empty>/`
  and trains only from real labeled samples (no synthetic fallback or fake
  accuracy).

## KEC Score Rules

- **Part A**: Q1-Q10, 0-2 marks each (maximum 20).
- **Part B**: Q11 Either/Or choice (`a` or `b`), up to 8 marks.
- **Part C**: Choose at most two of Q12-Q14; each has `i` and `ii` sub-marks up
  to 8 each (maximum 32).
- **Written Total**: Extracted from the independent Grand Total ROI and
  compared against `Calculated_Total (60)` (`VERIFIED` vs `CHECK MISMATCH`).
