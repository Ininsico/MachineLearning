# IoT Anomaly Detection: GAN + BERT Hybrid

A PyTorch pipeline for detecting malicious IoT network flows and explaining
why a flow was flagged. It trains a baseline MLP, augments the minority class
with a conditional GAN, retrains an MLP on the augmented data, then fine-tunes
a BERT model over templated flow descriptions to generate human-readable
explanations. Results are written as an HTML report, JSON metrics, and figures.

This project predates the repository's modern `src/train.py` layout. It is a
single orchestrated experiment rather than a packaged library.

## Dataset

The pipeline expects the flow export `02-14-2018.csv` at the project root. It
is a CICIDS-style capture with a `Label` column; the config maps:

- `Benign` -> 0
- `FTP-BruteForce` -> 1
- `SSH-Bruteforce` -> 1

The large CSV (hundreds of MB) is gitignored. Place it at
`ANOMOLY_DETECTION_FOR_IOT/02-14-2018.csv` before running. A configurable
`SAMPLE_SIZE` (default 200,000 rows) is drawn for the experiment.

## Pipeline

1. **Preprocess** - clean columns, encode categoricals, scale numerics, and
   create stratified train/validation/test splits (`preprocessor.py`).
2. **Baseline MLP** - train a residual MLP classifier without synthetic data.
3. **Conditional GAN** - learn the anomaly distribution and generate
   `GAN_SYNTHETIC_SAMPLES` (default 5,000) synthetic anomaly rows.
4. **Augmented MLP** - retrain the classifier with real + synthetic anomalies.
5. **Evaluate** - accuracy, precision, recall, F1, confusion matrix, ROC and
   precision-recall curves, per-class heatmap, and baseline-vs-augmented table.
6. **Explain** - convert flow features into templated sentences, fine-tune
   `bert-base-uncased`, and generate explanations for test predictions.
7. **Report** - write `results/reports/explanation_report.html` and a JSON
   metrics file.

## Project structure

```
ANOMOLY_DETECTION_FOR_IOT/
├── 02-14-2018.csv             # input flow export (gitignored)
├── config.py                  # dataset, model, and output configuration
├── main.py                    # end-to-end orchestrator
├── requirements.txt
├── src/
│   ├── data_processing/       # cleaning, scaling, splits
│   ├── models/                # GAN and MLP architectures
│   ├── training/              # GAN and classifier training loops
│   ├── evaluation/            # metrics and plotting suite
│   └── explainability/        # BERT explanation engine
├── data/                      # processed arrays and scalers (gitignored)
├── logs/                      # timestamped run logs (gitignored)
└── results/
    ├── models/                # saved weights (gitignored)
    ├── plots/                 # generated figures
    └── reports/               # HTML/JSON reports
```

## Quick start

```bash
cd ANOMOLY_DETECTION_FOR_IOT
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# put 02-14-2018.csv in this folder, then:
python main.py
```

The BERT stage downloads `bert-base-uncased` on first use. A CUDA GPU is
strongly recommended for the GAN/BERT stages; the code falls back to CPU but
will be slow. Training logs are written to `logs/run_<timestamp>.log`.

## Configuration

Edit `config.py` before running:

| Setting | Default | Meaning |
|---|---:|---|
| `SAMPLE_SIZE` | 200,000 | rows sampled from the CSV |
| `TEST_SIZE` / `VAL_SIZE` | 0.20 / 0.10 | hold-out fractions |
| `GAN_EPOCHS` | 200 | GAN training epochs |
| `GAN_SYNTHETIC_SAMPLES` | 5,000 | synthetic anomalies generated |
| `CLF_EPOCHS` | 30 | classifier epochs |
| `BERT_MODEL` | `bert-base-uncased` | explanation backbone |
| `NUM_EXPLAIN_SAMPLES` | 10 | test flows explained |

## Outputs

- `results/reports/explanation_report.html` - figures, comparison table, and
  explanations.
- `results/reports/*.json` - final metrics and explanations.
- `results/plots/` - GAN losses, training history, confusion matrix, ROC/PR
  curves, metric comparison, per-class heatmap.
- `results/models/` - classifier, GAN, and BERT weights (gitignored).
- `logs/` - full run log (gitignored).

## Notes and limitations

- The labels are reduced to a binary anomaly flag; the original attack types are
  retained only as metadata.
- GAN augmentation is evaluated by retraining the classifier, not by a separate
  held-out synthetic benchmark.
- BERT explanations are generated from templated feature descriptions; they are
  indicative, not causal attributions. SHAP/IG-style feature attributions would
  be a stronger complement.
- There is no automated test suite; the pipeline is validated by running
  `main.py` end-to-end and inspecting the report.
- `requirements.txt` is unpinned, so reproduce the environment before comparing
  numbers across machines.
