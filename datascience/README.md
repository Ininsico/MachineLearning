# Data Science Labs

Course lab exercises covering data loading, file formats, basic statistics,
similarity metrics, and nearest-neighbour methods. The folder mixes Python and
R implementations of the same exercises.

## Labs

| Lab | Contents |
|---|---|
| `lab1/` | Introductory R and Python exercises: area/name basics, case studies (`case1`-`case5`), and eight homework questions in both `homework/*.R` and `py/homework/*.py`. |
| `lab3/` | Reading the same records from CSV, TSV, fixed-width TXT, Excel, and JSON; pandas inspection; export back to CSV/TSV/XLSX. Includes `py/students.py` and its R twin `py/students.R`, plus Colab-ready notebooks under `ipynb/`. |
| `lab11/` | Similarity and distance from scratch: TF vectors, cosine, extended Jaccard, Euclidean distance, Minkowski and L-infinity distances, min-max normalization, simple matching coefficient (SMC), and k-nearest-neighbour ranking. |

## Layout

```
datascience/
├── lab1/
│   ├── case_studies/*.R
│   ├── homework/*.R
│   └── py/            # Python twins of the R exercises
├── lab3/
│   ├── py/            # task/netflix/students scripts, students.R
│   ├── ipynb/         # Colab versions
│   ├── data/          # input datasets
│   └── results/       # generated exports
└── lab11/             # metric demos and their printouts
```

## Running

Python scripts are self-contained and resolve data paths relative to their own
location in lab3, so they work from any directory:

```bash
cd datascience/lab3/py
python task.py
python netflix.py
python students.py
```

R exercises open in RStudio or run with `Rscript`:

```bash
Rscript datascience/lab1/case_studies/case1.R
Rscript datascience/lab3/py/students.R
```

Lab11 scripts are demonstrations that print metric matrices and rankings:

```bash
python datascience/lab11/docsim.py
python datascience/lab11/knn.py
python datascience/lab11/main.py
```

## Dependencies

- Python: `pip install -r requirements.txt` (`pandas`, `numpy`,
  `scikit-learn`, `matplotlib`, `openpyxl`)
- R: base R (the exercises use built-in functions only)

## Notes

- There is no root README or test suite for the folder; each lab is a set of
  teaching exercises.
- `lab1` has no dataset of its own; the exercises construct small values
  inline.
- Lab3 notebooks are designed for Google Colab and ask for an upload in the
  first cell; the `.py` versions use the local `data/` files.
- `lab11` is pure standard-library Python plus `math`; no external ML package is
  needed.
