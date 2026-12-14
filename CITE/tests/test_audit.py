import csv
import json
from pathlib import Path

from paths import TEST_CSV, TRAIN_CSV

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["healthy", "rust", "leaf_spot", "blight", "powdery_mildew", "mosaic"]


def test_no_exact_or_perceptual_train_test_duplicates():
    audit = json.loads((ROOT / "results" / "audit.json").read_text())
    assert audit["exact_file_hash_overlap"] == []
    assert audit["perceptual_similarity"]["pairs_over_0.999"] == 0
    assert audit["perceptual_similarity"]["pairs_over_0.99"] == 0
    assert audit["perceptual_similarity"]["max"] < 0.98


def test_split_is_disjoint_with_no_leakage():
    audit = json.loads((ROOT / "results" / "audit.json").read_text())
    assert audit["split"]["overlap"] == 0
    assert audit["split"]["train_n"] == 432
    assert audit["split"]["val_n"] == 108
    assert audit["split"]["val_fraction"] == 0.2


def test_class_counts_match_the_problem_statement():
    expected_train = {"healthy": 150, "rust": 110, "leaf_spot": 90,
                      "blight": 75, "powdery_mildew": 65, "mosaic": 50}
    expected_test = {c: 150 for c in CLASSES}
    train_rows = list(csv.DictReader(open(TRAIN_CSV)))
    test_rows = list(csv.DictReader(open(TEST_CSV)))
    for c, n in expected_train.items():
        assert sum(r["label"] == c for r in train_rows) == n
    for c, n in expected_test.items():
        assert sum(r["label"] == c for r in test_rows) == n


def test_model_files_are_the_supplied_ones():
    audit = json.loads((ROOT / "results" / "audit.json").read_text())
    assert audit["citenet_py_identical"] is True
    assert audit["pretrained_identical"] is True
    assert audit["image_sizes"]["train"] == [[96, 96]]
    assert audit["image_sizes"]["test"] == [[96, 96]]
