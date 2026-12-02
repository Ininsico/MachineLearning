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

tf = {k: [t.lower().split().count(w) for w in vocab] for k, t in docs.items()}
print("TF vector of D5:", dict((w, c) for w, c in zip(vocab, tf["D5"]) if c))

# ---------- STEP 2: MEASURES FROM SCRATCH ----------
def dot(x, y):
    return sum(a * b for a, b in zip(x, y))

def cosine(x, y):
    return dot(x, y) / math.sqrt(dot(x, x) * dot(y, y))

def ext_jaccard(x, y):
    d = dot(x, y)
    return d / (dot(x, x) + dot(y, y) - d)

def euclid(x, y):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(x, y)))

# ---------- STEP 3: PRINT MATRICES ----------
keys = list(docs)

def show(title, f):
    print(title)
    print("     " + "".join("%8s" % k for k in keys))
    for a in keys:
        print("%-5s" % a + "".join("%8.3f" % f(tf[a], tf[b]) for b in keys))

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