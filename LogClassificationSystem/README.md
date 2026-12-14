# Log Classification System

A hybrid log-classification service that routes each log message through the
cheapest competent tier: deterministic regex rules, then a sentence-transformer
embedding classifier, then an LLM fallback for hard legacy messages. It ships
with a FastAPI upload endpoint and a small CLI.

This folder is a wrapper around the full project in
[`project-nlp-log-classification/`](./project-nlp-log-classification/README.md).
See that README for the original architecture diagram and project background.

## Classification tiers

| Tier | Used for | Implementation |
|---|---|---|
| Regex | Known, repetitive log patterns | `processor_regex.py`; returns `None` when no rule matches |
| Embedding classifier | Unseen but semantically similar logs | SentenceTransformer `all-MiniLM-L6-v2` embeddings + a logistic-regression model loaded from `models/log_classifier.joblib` |
| LLM | Legacy CRM messages that need reasoning | Groq chat completion (`deepseek-r1-distill-llama-70b`) prompted to emit a category inside `<category>` tags |

Routing rules (`classify.py`):

- `LegacyCRM` source -> LLM tier.
- Every other source -> regex first; if no match, BERT/embedding tier.
- If the embedding classifier's maximum probability is below 0.5, return
  `Unclassified`.

## Project structure

```
LogClassificationSystem/
└── project-nlp-log-classification/
    ├── classify.py            # tier routing + CSV batch classification
    ├── processor_regex.py     # regex rules
    ├── processor_bert.py      # embedding + joblib classifier
    ├── processor_llm.py       # Groq LLM fallback
    ├── server.py              # FastAPI upload endpoint
    ├── models/log_classifier.joblib
    ├── training/              # notebook + synthetic dataset used to fit the classifier
    ├── resources/             # test.csv, sample output, architecture image
    ├── requirements.txt
    └── README.md              # original detailed project README
```

## Setup

```bash
cd LogClassificationSystem/project-nlp-log-classification
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The embedding model is downloaded by `sentence-transformers` on first run.
The classifier artifact is already present at `models/log_classifier.joblib`.

The LLM tier needs a Groq API key in the environment (never commit it):

```powershell
$env:GROQ_API_KEY = "your-key"      # PowerShell
# export GROQ_API_KEY=your-key      # bash
```

## Usage

### CLI

```bash
python classify.py
```

This runs `classify_csv("test.csv")` and writes `output.csv` with a
`target_label` column. Edit the `__main__` block to point at another CSV or to
classify an in-memory list of `(source, message)` pairs.

### API

```bash
uvicorn server:app --reload
```

Upload a CSV with `source` and `log_message` columns:

```bash
curl -X POST http://127.0.0.1:8000/classify/ -F "file=@resources/test.csv"
```

The endpoint validates the extension and required columns, appends
`target_label`, writes `resources/output.csv`, and returns it as a download.
Swagger UI is available at `/docs`.

## Outputs

- `output.csv` / `resources/output.csv` - input rows plus `target_label`.
- Server errors are returned as HTTP 400 for malformed uploads and HTTP 500 for
  processing failures.

## Limitations and security

- The LLM tier makes an external network call and requires a valid API key;
  offline deployments should disable or replace it.
- The embedding classifier is trained in the included notebook on synthetic
  logs; its labels are only as good as that dataset.
- There is no automated test suite in this project. Smoke-test with
  `resources/test.csv`.
- Uploaded files are written to `resources/output.csv` without authentication;
  do not expose the server publicly as-is.
