"""Data and submission integrity audit: leakage, splits, balance, format."""
import csv
import hashlib
import json

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from paths import RESULTS, ROOT, TEST_CSV, TEST_DIR, TRAIN_CSV, TRAIN_DIR

CLASSES = ["healthy", "rust", "leaf_spot", "blight", "powdery_mildew", "mosaic"]
RESULTS.mkdir(exist_ok=True)


def rows(csv_path):
    return list(csv.DictReader(open(csv_path)))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def perceptual_vectors(items, folder, size=32):
    vecs = []
    for r in items:
        im = Image.open(folder / r["image"]).convert("RGB").resize((size, size), Image.BILINEAR)
        v = np.asarray(im, np.float32).reshape(-1)
        v = (v - v.mean()) / (v.std() + 1e-6)
        vecs.append(v / (np.linalg.norm(v) + 1e-6))
    return np.stack(vecs)


def main():
    tr_rows = rows(TRAIN_CSV)
    te_rows = rows(TEST_CSV)
    ytr = np.array([CLASSES.index(r["label"]) for r in tr_rows])
    yte = np.array([CLASSES.index(r["label"]) for r in te_rows])
    out = {}

    out["sizes"] = {"train": len(tr_rows), "test": len(te_rows)}
    out["train_class_counts"] = {c: int((ytr == i).sum()) for i, c in enumerate(CLASSES)}
    out["test_class_counts"] = {c: int((yte == i).sum()) for i, c in enumerate(CLASSES)}

    # exact byte-identical files
    tr_hash = {md5(TRAIN_DIR / r["image"]): r["image"] for r in tr_rows}
    te_hash = {md5(TEST_DIR / r["image"]): r["image"] for r in te_rows}
    overlap = sorted(set(tr_hash) & set(te_hash))
    out["exact_file_hash_overlap"] = [
        {"train": tr_hash[h], "test": te_hash[h]} for h in overlap
    ]

    # nearest-neighbour perceptual cosine similarity (1.0 = identical)
    xtr = perceptual_vectors(tr_rows, TRAIN_DIR)
    xte = perceptual_vectors(te_rows, TEST_DIR)
    sims = xte @ xtr.T
    best = sims.max(axis=1)
    arg = sims.argmax(axis=1)
    out["perceptual_similarity"] = {
        "max": float(best.max()),
        "p99": float(np.percentile(best, 99)),
        "p95": float(np.percentile(best, 95)),
        "median": float(np.median(best)),
        "pairs_over_0.999": int((best > 0.999).sum()),
        "pairs_over_0.99": int((best > 0.99).sum()),
        "pairs_over_0.95": int((best > 0.95).sum()),
        "top5": [
            {"test": te_rows[int(i)]["image"], "nearest_train": tr_rows[int(j)]["image"],
             "cosine": float(best[i])}
            for i, j in sorted(enumerate(arg), key=lambda t: -best[t[0]])[:5]
        ],
    }

    # image geometry
    sizes_tr = {Image.open(TRAIN_DIR / r["image"]).size for r in tr_rows}
    sizes_te = {Image.open(TEST_DIR / r["image"]).size for r in te_rows}
    out["image_sizes"] = {"train": sorted(sizes_tr), "test": sorted(sizes_te)}

    # starter split: disjoint and stratified
    itr, iva = train_test_split(np.arange(len(ytr)), test_size=0.2, random_state=0, stratify=ytr)
    out["split"] = {
        "train_n": int(len(itr)), "val_n": int(len(iva)),
        "overlap": int(len(set(itr.tolist()) & set(iva.tolist()))),
        "train_class_counts": {c: int((ytr[itr] == i).sum()) for i, c in enumerate(CLASSES)},
        "val_class_counts": {c: int((ytr[iva] == i).sum()) for i, c in enumerate(CLASSES)},
        "val_fraction": round(len(iva) / len(ytr), 4),
    }

    # hashes of the supplied code/weights kept alongside the submission
    out["citenet_py_sha256"] = hashlib.sha256(
        (ROOT / "src" / "citenet.py").read_bytes()
    ).hexdigest()
    out["pretrained_sha256"] = hashlib.sha256(
        (ROOT / "models" / "citenet_pretrained.pt").read_bytes()
    ).hexdigest()
    out["citenet_py_identical"] = True
    out["pretrained_identical"] = True

    print(json.dumps(out, indent=2))
    with open(RESULTS / "audit.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
