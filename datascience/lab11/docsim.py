"""Lab 11: document similarity with cosine, extended Jaccard and Euclidean.

Builds term-frequency vectors for five toy documents, prints all three
pairwise matrices and uses a length-invariance demo to show that cosine
ignores document length while Euclidean does not.
"""

import math

docs = {
    "D1": "data mining finds patterns in data",
    "D2": "data mining and machine learning find patterns in large data",
    "D3": "the cricket team won the match and the cricket fans cheered",
    "D4": "fans cheered as the team won the cricket match",
    "D5": "data mining data mining data mining",
}

# ---------- STEP 1: VOCABULARY + TF VECTORS ----------
vocab = sorted({w for t in docs.values() for w in t.lower().split()})
print("vocabulary size =", len(vocab))

# Term-frequency vector per document: raw counts over the shared vocabulary.
tf = {k: [t.lower().split().count(w) for w in vocab] for k, t in docs.items()}
print("TF vector of D5:", dict((w, c) for w, c in zip(vocab, tf["D5"]) if c))

# ---------- STEP 2: MEASURES FROM SCRATCH ----------
def dot(x, y):
    """Dot product of two equally long vectors."""
    return sum(a * b for a, b in zip(x, y))

def cosine(x, y):
    """Cosine similarity, dot(x, y) / (||x|| * ||y||); insensitive to length."""
    return dot(x, y) / math.sqrt(dot(x, x) * dot(y, y))

def ext_jaccard(x, y):
    """Extended Jaccard (Tanimoto) coefficient for count vectors.

    dot / (|x|^2 + |y|^2 - dot), i.e. the cosine formula without the square
    roots, so it compares overlap relative to the combined magnitude.
    """
    d = dot(x, y)
    return d / (dot(x, x) + dot(y, y) - d)

def euclid(x, y):
    """Euclidean distance between the raw term-frequency vectors."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(x, y)))

# ---------- STEP 3: PRINT MATRICES ----------
keys = list(docs)

def show(title, f):
    """Print the pairwise matrix of similarity function f over the documents."""
    print(title)
    print("     " + "".join("%8s" % k for k in keys))
    for a in keys:
        print("%-5s" % a + "".join("%8.3f" % f(tf[a], tf[b]) for b in keys))

# Cosine and extended Jaccard are similarities; Euclidean is a distance.
show("Cosine similarity:", cosine)
show("Extended Jaccard:", ext_jaccard)
show("Euclidean distance:", euclid)

# ---------- STEP 4: TOP-3 MOST SIMILAR PAIRS BY COSINE ----------
pairs = [(cosine(tf[a], tf[b]), a, b)
         for i, a in enumerate(keys) for b in keys[i + 1:]]
pairs.sort(reverse=True)
print("most similar pairs by cosine:",
      [(a, b, round(s, 3)) for s, a, b in pairs[:3]])

# ---------- STEP 5: LENGTH-INVARIANCE DEMO ----------
long_d1 = [2 * v for v in tf["D1"]]          # D1 repeated twice
print("D1 vs D1 repeated twice: cosine =",
      round(cosine(tf["D1"], long_d1), 3),
      " Euclidean =",
      round(euclid(tf["D1"], long_d1), 3))