# Libraries - Learning Snippets

A study folder of small Python examples, kept as a personal reference. It is
not a package and has no unified test suite or requirements file. Each snippet
is standalone.

## Contents

| Folder | What is inside |
|---|---|
| `numpy/` | Array creation, dimensions, and a small NaN-imputation + min-max scaling exercise. |
| `Pandas1/` | Commented pandas cheat-sheet: Series/DataFrame construction, reading files, inspection, selection, and missing data. |
| `Sckilearn/` | Short examples: California housing linear regression, Iris KNN classification, and Iris KMeans clustering with a 2D plot. |
| `librosa/` | Audio feature demos: waveform/spectrogram, chroma, and MFCC. Each expects `test.wav` in the working directory (not committed). |
| `KMeansCluster/` | A small structured app that predicts a student's next-semester average from semester history (despite the folder name, it uses Ridge regression). |
| `SupervisedLearning/` | `Main.py` is a long set of personal ML notes and commented visualization examples (KNN, PCA, decision boundaries), not an executable pipeline. |

## KMeansCluster

This is the only folder with a module layout:

```bash
cd Libraries/KMeansCluster
python main.py
```

- `dataset/student_data_clean.csv` and `dataset/test.csv` are bundled.
- `src/data_processor.py` cleans records and aggregates them per semester.
- `src/models.py` builds lagged features and fits a scaled Ridge regressor.
- `src/reporter.py` prints R2, MAE, and a tolerance-based accuracy.
- `main.py` trains on the main file and optionally evaluates on the held-out
  student file.

Dependencies: `pandas`, `numpy`, `scikit-learn`.

## Running the snippets

Most files are scripts, not modules:

```bash
cd Libraries/numpy
python numpybasics.py
```

For the librosa demos, place a `test.wav` next to the scripts first. The
scikit-learn examples download the California housing data on first use; the
Iris examples use the built-in loader.

## Notes

- Install the shared requirements with `pip install -r requirements.txt`; add
  `librosa` extras as needed for audio decoding.
- No tests. These snippets are intentionally small and sometimes contain
  commented-out experiments.
- The folder is best treated as executable notes; the 25 top-level mini
  projects show the repository's production-style layout.
