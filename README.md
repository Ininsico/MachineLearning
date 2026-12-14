# Machine Learning Portfolio

A collection of standalone machine-learning projects: production-style mini
pipelines with tests, applied competition and research work, and older
coursework. Each project is self-contained - there is no shared package, no
monorepo tooling, and no global install step. Pick a folder, create a virtual
environment, and run it.

---

## Repository at a glance

| | |
|---|---|
| **Mini ML/RL projects** | 25 self-contained pipelines with `src/`, tests, and measured READMEs |
| **Applied projects** | 2 end-to-end case studies (CITE leaf health, air-quality regression) |
| **Legacy / research** | 10 older projects: coursework, experiments, a thesis pipeline, a live try-on app |
| **Primary stack** | Python 3.12, scikit-learn, XGBoost, PyTorch, pandas, Matplotlib |
| **Testing** | 123 automated tests across the 25 mini projects, plus suites in several applied/legacy projects |
| **Artifact policy** | Generated results, large datasets, and model weights are gitignored; small reproducibility datasets are bundled |

---

## Quick start

Pick any modern project and run it from its own folder:

```bash
cd IrisSpeciesClassifier
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

python -m src.train             # train, evaluate, write results/
python -m pytest                # run the project's tests
```

Prediction or play CLIs follow the same pattern, for example:

```bash
python -m src.predict --input path/to/raw_rows.csv   # supervised projects
python -m src.play                                   # reinforcement-learning projects
```

Each project README documents its own flags, outputs, and limitations.

---

## Project catalog

### Applied ML case studies

| Project | What it does | Headline result | Entry point |
|---|---|---|---|
| [`CITE`](./CITE/README.md) | CITE 2026 Hazara leaf-health classifier on a fixed CITE-Net architecture | Test macro F1 **0.9833**, FINAL **0.9836** | `python -m src.train` |
| [`AirPollutionDataTraining`](./AirPollutionDataTraining/README.md) | Daily AQI regression from six pollutants plus calendar features | XGBoost hold-out **R2 0.942** (CV RMSE 31.71) | `python -m src.train` |

### Mini ML and RL portfolio

Twenty-five projects share the same conventions: validated data loading, a real
benchmark with cross-validation or a fixed-seed training loop, saved model or
policy artifacts, prediction/play CLIs, tests, and a measured README.

#### Classical supervised learning

| Project | Task | Best model | Headline result |
|---|---|---|---|
| [`IrisSpeciesClassifier`](./IrisSpeciesClassifier/README.md) | 3-class classification | Logistic regression | 0.958 CV macro F1 |
| [`BreastCancerDiagnosis`](./BreastCancerDiagnosis/README.md) | Binary classification | Logistic regression | 0.974 hold-out accuracy, 0.995 ROC AUC |
| [`DiabetesProgression`](./DiabetesProgression/README.md) | Regression | Ridge | 0.454 hold-out R2 |
| [`DigitsRecognizer`](./DigitsRecognizer/README.md) | 10-class classification | Hist gradient boosting | 0.961 hold-out accuracy |
| [`CaliforniaHousingPrices`](./CaliforniaHousingPrices/README.md) | Regression | Hist gradient boosting | 0.846 hold-out R2 |
| [`TitanicSurvival`](./TitanicSurvival/README.md) | Binary classification | Hist gradient boosting | 0.821 hold-out accuracy |
| [`HeartDiseaseRisk`](./HeartDiseaseRisk/README.md) | Binary classification | Logistic regression | 0.833 hold-out accuracy, 0.950 ROC AUC |
| [`WineQualityRating`](./WineQualityRating/README.md) | Regression | Random forest | 0.524 hold-out R2 |
| [`PalmerPenguinsClassifier`](./PalmerPenguinsClassifier/README.md) | 3-class classification | Logistic regression | 0.985 hold-out accuracy |
| [`CreditCardFraudDetection`](./CreditCardFraudDetection/README.md) | Imbalanced classification | Random forest | 0.919 ROC AUC, 0.396 average precision |
| [`WineTypeClassifier`](./WineTypeClassifier/README.md) | 3-class classification | Random forest | 0.979 CV macro F1 |
| [`BikeSharingDemand`](./BikeSharingDemand/README.md) | Regression | Hist gradient boosting | 0.894 hold-out R2 |
| [`StudentPerformance`](./StudentPerformance/README.md) | Regression | Random forest | 0.199 hold-out R2 |
| [`PulsarStarDetection`](./PulsarStarDetection/README.md) | Imbalanced classification | Random forest | 0.934 hold-out macro F1, 0.970 ROC AUC |

#### Unsupervised, text, time series, and recommendation

| Project | Task | Method | Headline result |
|---|---|---|---|
| [`CustomerSegmentation`](./CustomerSegmentation/README.md) | Clustering | KMeans + silhouette | k = 5, silhouette 0.555 |
| [`SmsSpamDetector`](./SmsSpamDetector/README.md) | Text classification | TF-IDF + linear SVC | 0.928 hold-out spam F1 |
| [`SensorAnomalyDetection`](./SensorAnomalyDetection/README.md) | Anomaly detection | Isolation Forest | 0.929 F1, 0.999 ROC AUC |
| [`AirPassengersForecast`](./AirPassengersForecast/README.md) | Time-series regression | Ridge on lag features | RMSE 19.9 vs 50.0 seasonal naive |
| [`MovieRecommender`](./MovieRecommender/README.md) | Collaborative filtering | Biased matrix factorization | RMSE 0.717 vs 1.040 baseline |
| [`DigitsPCA`](./DigitsPCA/README.md) | Dimensionality reduction | PCA + logistic regression | 95.1% variance in 40 components, 0.968 CV accuracy |

#### Reinforcement learning

| Project | Environment | Algorithm | Headline result |
|---|---|---|---|
| [`GridWorldQLearning`](./GridWorldQLearning/README.md) | Custom 6x6 grid | Tabular Q-learning | 100% success, optimal 10-step route |
| [`CliffWalkingSARSA`](./CliffWalkingSARSA/README.md) | Gymnasium CliffWalking-v1 | SARSA vs Q-learning | Q-learning -13 optimal path, SARSA -17 safe path |
| [`MultiArmedBandit`](./MultiArmedBandit/README.md) | 10-arm Bernoulli bandit | Epsilon-greedy, UCB1, Thompson | Thompson regret 58.2 vs 70.5 / 152.3 |
| [`TicTacToeQLearning`](./TicTacToeQLearning/README.md) | Tic-tac-toe vs random | Tabular Q-learning | 99.0% wins, 1.0% draws |
| [`BlackjackMonteCarlo`](./BlackjackMonteCarlo/README.md) | Gymnasium Blackjack-v1 | Every-visit Monte Carlo | -0.048 mean reward per hand |

### Legacy, coursework, and research

These projects predate the standard layout above, use different conventions, or
serve a different purpose. They are kept because they are useful references.

| Project | What it is | Docs |
|---|---|---|
| [`ANOMOLY_DETECTION_FOR_IOT`](./ANOMOLY_DETECTION_FOR_IOT/README.md) | GAN-augmented MLP anomaly detector for IoT flow data, with a BERT explanation stage and HTML report | Full README; PyTorch + Transformers |
| [`Bias_Variance_Predictor`](./Bias_Variance_Predictor/README.md) | Streamlit app that decomposes error into bias and variance across model complexity | Full README; has tests |
| [`clothchanger`](./clothchanger/README.md) | Real-time virtual try-on: YOLO segmentation/pose, garment warping, FastAPI + MJPEG UI | Full README; GPU recommended |
| [`datascience`](./datascience/README.md) | Course labs: file formats, pandas, similarity metrics, KNN, document similarity (Python and R) | Lab READMEs |
| [`ECommereceFraudDetection`](./ECommereceFraudDetection/README.md) | Coursework fraud detector comparing logistic regression, random forest, and SVM | Full README |
| [`Language`](./Language/README.md) | Experimental transformer/AGI architecture scripts - research notes, not a packaged library | README with caveats |
| [`Libraries`](./Libraries/README.md) | Learning snippets for NumPy, pandas, scikit-learn, librosa, and a small KMeans prediction app | README index |
| [`LogClassificationSystem`](./LogClassificationSystem/README.md) | Hybrid log classifier: regex, sentence-transformer embeddings, and an LLM fallback, served with FastAPI | Subproject README |
| [`Research`](./Research/README.md) | Thesis-oriented heavy-metal removal research pipeline with a full 1,400-line report | Full report in subfolder |
| [`spaceexploration`](./spaceexploration/README.md) | Hazardous near-Earth-object prediction with a PyTorch MLP and sklearn baselines | README; needs `data/neo.csv` |

---

## Repository conventions

### Modern project layout

The 25 mini projects and the two applied projects follow the same pattern:

```
ProjectName/
├── README.md              # dataset, measured results, usage, limitations
├── requirements.txt
├── pytest.ini
├── data/                  # bundled CSV or a data-source note
├── src/
│   ├── config.py          # paths, constants, defaults
│   ├── data.py            # loading, validation, feature construction
│   ├── models.py          # candidate estimators
│   ├── modeling.py        # CV, metrics, plots
│   ├── train.py           # benchmark -> select -> refit -> persist
│   └── predict.py         # batch inference
├── tests/
│   └── test_pipeline.py
└── results/               # generated, gitignored
```

Reinforcement-learning projects replace `data/data.py` with `env.py`/`agent.py`
and add `play.py`; their `results/` holds Q-tables, metrics, and learning
curves.

### Running commands

Always run from the project directory so `src` resolves as a package. Use
`python -m src.train`, `python -m src.predict`, and `python -m pytest`. Do not
run scripts by path unless the project README says otherwise.

### Data and artifacts

- `results/`, `models/`, large CSVs, archives, checkpoints, and images are
  gitignored at the repository root. Rerunning `python -m src.train` recreates
  them.
- Small public datasets needed to reproduce a project are committed under
  `data/` (force-added where the global ignore rules would otherwise exclude
  them).
- Projects whose datasets are too large or private (`CITE`, `spaceexploration`,
  `clothchanger`, parts of `Research`) document how to obtain or regenerate
  their inputs.
- Synthetic datasets are generated deterministically from a fixed seed inside
  the project; no download is required.

### Testing

Modern projects each have a focused suite: schema validation, feature
transformations, metric edge cases, model-bundle round trips, and an end-to-end
smoke test. Run one project at a time:

```bash
cd IrisSpeciesClassifier && python -m pytest
```

Older projects vary: `Bias_Variance_Predictor` and
`Research/heavy_metal_removal_ml` have pytest suites; others rely on manual
smoke runs documented in their READMEs.

### Style

- ASCII console output (Windows `cp1252` safe); UTF-8 is fine inside Markdown.
- Standard library + the project's pinned requirements; no hidden global
  installs.
- Comments explain non-obvious logic and invariants, not syntax.
- New projects should include a README with measured results, not just
  instructions.

---

## Environment

Python 3.12 is the primary interpreter. The common stack is:

```
pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn, joblib, pytest
```

Reinforcement-learning projects add `gymnasium`; PyTorch projects
(`CITE`, `ANOMOLY_DETECTION_FOR_IOT`, `Language`, `spaceexploration`, parts of
`Research`) use `torch`, optionally with CUDA. Install per project rather than
globally.

Windows notes:

- Use `python -m venv .venv` and `.venv\Scripts\activate`.
- Matplotlib scripts use the `Agg` backend where they save files, so they run
  headless.
- Console output avoids non-ASCII characters to prevent `UnicodeEncodeError`
  on legacy code pages.

---

## Adding a new project

1. Create a new top-level folder with a descriptive PascalCase name.
2. Use the standard `data/`, `src/`, `tests/`, `results/` layout.
3. Validate input data with clear error messages before modelling.
4. Split before feature engineering; never select on the test set.
5. Compare at least a baseline, persist the best model with its feature
   contract, and provide a prediction CLI.
6. Add tests: data schema, feature shape/completeness, metric correctness, and
   one end-to-end smoke run.
7. Write a README with the dataset, measured metrics, commands, outputs, and
   limitations. Add the project to this file.

---

## Security and repository history

- Never commit secrets. API keys (for example `GROQ_API_KEY` used by the log
  classifier) are read from the environment.
- The repository was reset during a cleanup that removed abandoned projects,
  leaked credentials, and personal health information. Older experiments are
  intentionally not referenced here.
- If you find a leaked token in any file, rotate it immediately and open an
  issue or remove it in a private commit.

---

## License and status

This is a personal learning and research collection, not a production package.
Individual projects may carry their own academic or usage notes; check the
project README before reusing code or data.
