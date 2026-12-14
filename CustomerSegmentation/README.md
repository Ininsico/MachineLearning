# Customer Segmentation

Segment mall customers into behavioural groups with KMeans. The pipeline
standardises annual income and spending score, scans k = 2..10, selects the
number of clusters by silhouette score, and saves both the fitted model and
per-customer segment labels.

## Dataset

200 customers from the bundled Mall Customers dataset (`data/Mall_Customers.csv`).
Features used for clustering: **annual income (k$)** and **spending score
(1-100)**. Customer ID, age, and gender remain in the output for analysis.
See [`data/README.md`](data/README.md).

## Results

- **Best k = 5** by silhouette score (0.5547).
- Cluster sizes: 81, 39, 22, 35, 23 customers.
- Centroids (income k$, spending score): (55.3, 49.5), (86.5, 82.1),
  (25.7, 79.4), (88.2, 17.1), (26.3, 20.9).

The five groups correspond to the familiar mall-customer archetypes: average
income/average spend, high income/high spend, low income/high spend, high
income/low spend, and low income/low spend.

### Silhouette scan

| k | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 269.69 | 0.3213 |
| 3 | 157.70 | 0.4666 |
| 4 | 108.92 | 0.4939 |
| 5 | **65.57** | **0.5547** |
| 6 | 55.06 | 0.5399 |
| 7 | 44.86 | 0.5281 |
| 8 | 37.23 | 0.4552 |
| 9 | 32.39 | 0.4571 |
| 10 | 29.98 | 0.4432 |

## Project structure

```
CustomerSegmentation/
├── data/Mall_Customers.csv    # bundled real dataset
├── src/
│   ├── config.py              # paths and defaults
│   ├── data.py                # loading + feature frame
│   ├── train.py               # k scan, selection, artifacts
│   └── predict.py             # assign new customers to segments
├── tests/test_pipeline.py
├── pytest.ini
├── requirements.txt
└── results/                   # generated, gitignored
```

## Quickstart

```bash
cd CustomerSegmentation
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
```

## Usage

```bash
python -m src.train --min-clusters 2 --max-clusters 12 --seed 7
python -m src.predict --input data/Mall_Customers.csv --output results/segments.csv
```

| Flag | Default | Description |
|---|---|---|
| `--data` | bundled CSV | Optional raw dataset |
| `--out` | `results/` | Artifact directory |
| `--min-clusters` / `--max-clusters` | 2 / 10 | k scan range |
| `--seed` | 42 | KMeans seed |

## Outputs

- `results/metrics.json` — selected k, silhouette, full candidate table,
  cluster sizes, centroids.
- `results/models/kmeans.joblib` — scaler + fitted KMeans + feature contract.
- `results/customer_segments.csv` — every customer with a `cluster` label.
- `results/figures/elbow_silhouette.png`, `cluster_scatter.png`.

## Methodology

1. Load the CSV and select the two clustering features.
2. Standardise features so income (thousands) and spending (1-100) contribute
   equally to distance.
3. Fit KMeans for each k in the scan range and record inertia and silhouette.
4. Select the k with the highest silhouette, refit, and map centroids back to
   the original units.
5. Persist scaler + model so new customers are transformed exactly like
   training data.

## Testing

```bash
python -m pytest
```

Three tests cover dataset loading, numeric/complete feature construction, and
KMeans + silhouette on a sample.

## Limitations

Clustering is unsupervised and silhouette is only a geometric heuristic: the
"right" number of segments depends on the business question. The dataset has
200 rows and two behavioural features; age and gender are available but were
not used for the final segmentation.
