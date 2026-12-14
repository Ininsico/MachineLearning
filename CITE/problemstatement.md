CITE 2026 — What To Do (Only the Important Stuff)
Goal
Fine-tune CITE-Net (pre-trained, ~2M params, never seen a leaf) to classify leaf photos into 6 classes. CPU only. 4 hours.

Classes (unbalanced training data)
Class	Train photos
healthy	150
rust	110
leaf_spot	90
blight	75
powdery_mildew	65
mosaic	50
Train: 540 images, 96×96 px

Hidden test: 900 images (150/class), different camera (different light, colour, background)

Scoring (what actually matters)
Test score = (macro precision + macro recall + macro F1) / 3 on hidden test

Gap = train F1 − hidden test F1

FINAL = Test score − 0.5 × (Gap − 0.03), no penalty if Gap ≤ 0.03

→ Do well on new photos. Do NOT memorise training photos.

Hard Rules
CPU only — no GPU, no Colab GPU

Do NOT change the model architecture or preprocess() function

Only supplied training photos — no outside images, no hand-labelling

One final model per team

AI tools allowed but must be documented

What You Must Produce
TEAMNAME_model.pt — saved with last cell of starter notebook (6 classes, architecture unchanged)

TEAMNAME_notebook.ipynb — your training code

TEAMNAME_report (PDF or .md) — one page