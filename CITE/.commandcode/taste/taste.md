# Taste — Command Code

## Validation & rigor
- Expects airtight validation before trusting results: proper stratified train/val/test splits with no overlap or leakage, real automated tests, and evidence for claims — pushes back on suspiciously high scores (e.g. "98% would it not be too much?") instead of accepting them. Confidence: 0.75

## Workflow & repo hygiene
- Wants a clean, properly organized project structure — code separated into clear modules/folders and all scratch/temporary files deleted — not loose scripts scattered around. Confidence: 0.7
- Under deadline pressure, prioritizes shipping the finished deliverables (clean structure, README/report, tests, demo) over squeezing out further experimental gains — once results are good enough, stop running extra experiments and close everything out. Confidence: 0.65

## Reporting
- Expects write-ups that demonstrate rather than assert: explicitly explain how each issue was handled (e.g. overfitting diagnosis, how accuracy was achieved) with supporting evidence, plus the relative metrics/reports. Confidence: 0.65
- Wants documentation to be exhaustive about implementation internals — every hyperparameter, loss/optimizer setting, activation function, batch mechanics, and augmentation range spelled out — and accompanied by real generated figures (architecture, pipeline, curves, confusion matrix) embedded in the docs, not just prose claims. Confidence: 0.75
