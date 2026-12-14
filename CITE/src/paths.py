from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAIN_CSV = DATA / "train.csv"
TRAIN_DIR = DATA
TEST_CSV = DATA / "test_private" / "test_labels.csv"
TEST_DIR = DATA / "test_private"
PRETRAINED = ROOT / "models" / "citenet_pretrained.pt"
MODEL = ROOT / "CITE_model.pt"
RESULTS = ROOT / "results"
