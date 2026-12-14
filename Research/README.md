# Research

Research-grade pipelines that go beyond the teaching projects. Each subfolder
is a self-contained study with its own data-acquisition strategy, evaluation
protocol, and report.

## Projects

| Folder | Topic | Documentation |
|---|---|---|
| [`heavy_metal_removal_ml`](./heavy_metal_removal_ml/README.md) | Predict heavy-metal removal/tolerance from wastewater biofilm community composition | Full 1,400-line report in the subfolder |

## Heavy-metal removal pipeline: headline findings

From the full report (all numbers reproducible from the committed code):

- **Real public data, end to end.** 250 amplicon samples from six MGnify
  wastewater studies yielded 1,643 genera; after QC, 248 samples x 114 genera
  remained, giving a 114 x 255 supervised table.
- **Community composition carries essentially no signal for this label.** Five
  binary phylum features reach ROC-AUC 1.000 while the full 248-dimensional CLR
  abundance profile reaches only 0.422. Permutation importance and SHAP agree:
  the task is solved by lineage membership, not ecology.
- **The label set is the binding constraint.** Only 10 of 114 genera carry a
  curated literature label, so test metrics rest on very few positives.
- **External validation is reported honestly.** The one metal/sample pair with
  both a literature expectation and a measurement (arsenate in the SM biofilm)
  agrees within 1.9 percentage points; Ni and Cr predictions disagree with
  measurements, and the SM biofilm could not be scored by the classifier because
  its dominant genus is absent from the training taxonomy.
- **GPU backend measured.** The MLP runs on a GTX 1050 Ti with peak GPU memory
  around 155 MiB and no OOM risk; the report includes full resource numbers.

## Layout

```
Research/
└── heavy_metal_removal_ml/
    ├── README.md          # full report: methods, results, limitations
    ├── run_pipeline.py    # CLI entry point
    ├── src/               # acquisition, features, models, evaluation, GPU backend
    ├── tests/             # pytest suite (41 tests per the report)
    ├── r/                 # R helpers for MGnify retrieval and SRA metadata
    ├── data/              # cached/downloaded data (gitignored)
    ├── results/           # generated artifacts (gitignored)
    └── models/            # trained models (gitignored)
```

## Quick start

```bash
cd Research/heavy_metal_removal_ml
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py --help
```

Common commands are documented in the subfolder README, including a fast
sklearn-only run, a full GPU run, and a deterministic offline surrogate that
requires no network or R.

## Testing

```bash
cd Research/heavy_metal_removal_ml
python -m pytest
```

The report records 41 passing tests in about 8 seconds. Tests cover dataset
construction, leakage guards, GPU backend behaviour, and metric correctness
(including regressions for three bugs found during development).

## Notes

- The 1,400-line subfolder README is the canonical report; this file is only a
  map. Do not duplicate or replace it.
- The pipeline needs network access for MGnify acquisition unless a cache or the
  offline surrogate is used.
- R is only needed for the retrieval/metadata helper scripts.
