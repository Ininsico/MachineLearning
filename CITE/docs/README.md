# Documentation index

Everything about the submitted CITE-Net model, from the problem statement to the exact BatchNorm
recalibration loop.

| Document | What it covers |
|---|---|
| [01_PROBLEM.md](01_PROBLEM.md) | Task, classes, scoring formula, hard rules, deliverables |
| [02_DATA.md](02_DATA.md) | Dataset, CSV schema, split, camera shift, integrity audit |
| [03_ARCHITECTURE.md](03_ARCHITECTURE.md) | Every layer, shape, activation, parameter, state-dict key |
| [04_TRAINING.md](04_TRAINING.md) | Exact batch pipeline, loss math, optimiser, cosine schedule, SWA, seeds |
| [05_AUGMENTATION.md](05_AUGMENTATION.md) | Every augmentation operation, probability, range and rationale |
| [06_EVALUATION.md](06_EVALUATION.md) | Metric formulas, test results, per-class report, audit, CV |
| [07_OVERFITTING.md](07_OVERFITTING.md) | Baseline vs final, full-data last epoch vs SWA, gap penalty |
| [08_SERVER.md](08_SERVER.md) | Live upload server, endpoints, Grad-CAM implementation, latency |
| [09_REPRODUCIBILITY.md](09_REPRODUCIBILITY.md) | Commands, hardware, runtimes, checksums, expected outputs |
| [10_AI_TOOLS.md](10_AI_TOOLS.md) | AI tools used, what they did, what they got wrong |
| [11_DECISIONS.md](11_DECISIONS.md) | Design decisions, rejected alternatives, trade-offs |
| [12_JUDGE_QA.md](12_JUDGE_QA.md) | Judge Q&A: exact answers, evidence paths, disclosures |

Top-level artifacts:

* [`../README.md`](../README.md) — project overview and quick start.
* [`../CITE_report.md`](../CITE_report.md) — the required one-page report.
* [`../results/evaluation_report.md`](../results/evaluation_report.md) — full evaluation write-up.
* [`../configs/final.yaml`](../configs/final.yaml) — canonical hyperparameter record.

All figures are in [`../results/figures/`](../results/figures/).
