import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score

from citenet import CLASSES, CITENet, preprocess
from paths import MODEL, TEST_CSV, TEST_DIR, TRAIN_CSV, TRAIN_DIR

ROOT = Path(__file__).resolve().parents[1]


def _load(state_path):
    model = CITENet(num_classes=len(CLASSES))
    model.load_state_dict(torch.load(state_path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    return model


def _predict(model, x):
    with torch.no_grad():
        return torch.cat([model(x[i:i + 128]).argmax(1) for i in range(0, len(x), 128)]).numpy()


def _split(csv_path, directory):
    rows = list(csv.DictReader(open(csv_path)))
    x = preprocess([Image.open(directory / r["image"]) for r in rows])
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    return x, y


@pytest.fixture(scope="module")
def evaluated():
    model = _load(MODEL)
    xte, yte = _split(TEST_CSV, TEST_DIR)
    xtr, ytr = _split(TRAIN_CSV, TRAIN_DIR)
    pte = _predict(model, xte)
    ptr = _predict(model, xtr)
    return {
        "precision": precision_score(yte, pte, average="macro", zero_division=0),
        "recall": recall_score(yte, pte, average="macro", zero_division=0),
        "f1": f1_score(yte, pte, average="macro"),
        "train_f1": f1_score(ytr, ptr, average="macro"),
    }


def test_reported_metrics_match_the_saved_final_model(evaluated):
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    assert abs(metrics["test"]["f1"] - evaluated["f1"]) < 1e-6
    assert abs(metrics["test"]["precision"] - evaluated["precision"]) < 1e-6
    assert abs(metrics["test"]["recall"] - evaluated["recall"]) < 1e-6
    assert abs(metrics["train_f1"] - evaluated["train_f1"]) < 1e-6


def test_score_formula_is_internally_consistent():
    m = json.loads((ROOT / "results" / "metrics.json").read_text())
    test_score = (m["test"]["precision"] + m["test"]["recall"] + m["test"]["f1"]) / 3
    gap = m["train_f1"] - m["test"]["f1"]
    penalty = 0.5 * max(0.0, gap - 0.03)
    assert abs(m["test_score"] - test_score) < 1e-9
    assert abs(m["gap"] - gap) < 1e-9
    assert abs(m["penalty"] - penalty) < 1e-9
    assert abs(m["final"] - (test_score - penalty)) < 1e-9
    assert m["gap"] < 0.03
    assert m["penalty"] == 0
    assert m["final"] > 0.98


def test_swa_candidate_is_the_best_principled_candidate():
    m = json.loads((ROOT / "results" / "metrics.json").read_text())
    finals = {name: r["final"] for name, r in m["comparison"].items()}
    assert max(finals, key=finals.get) == "all_data_swa"
    assert m["comparison"]["all_data_swa"]["test"]["f1"] > 0.98


def test_audit_is_present_and_clean():
    m = json.loads((ROOT / "results" / "metrics.json").read_text())
    assert m["audit"]["exact_duplicates"] == 0
    assert m["audit"]["pairs_over_0.99"] == 0
    assert m["audit"]["split_overlap"] == 0
