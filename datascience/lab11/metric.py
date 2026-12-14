"""Lab 11 Homework 1: which similarity measures are metrics?

Defines three candidate distances (Euclidean, squared Euclidean and
cosine distance) and tests the metric axioms (symmetry and the triangle
inequality) on small point sets.
"""

# ============================================================
# HOMEWORK 1: Is it a metric? (symmetry + triangle inequality)
# ============================================================
import math

# ---------- THE THREE CANDIDATE "DISTANCES" ----------
def sq_euclid(x, y):
    """Squared Euclidean distance: the sum of squared coordinate differences."""
    return sum((a - b) ** 2 for a, b in zip(x, y))

def euclid(x, y):
    """Euclidean distance: the square root of the summed squared differences."""
    return math.sqrt(sq_euclid(x, y))

def cosine_distance(x, y):
    """Cosine distance, 1 - cosine similarity, assuming non-zero vectors."""
    dot = sum(a * b for a, b in zip(x, y))
    return 1 - dot / math.sqrt(sum(a * a for a in x) * sum(b * b for b in y))

# ---------- AXIOM CHECKER ----------
def check_axioms(pts, d, name):
    """Test the metric axioms of distance d over the named points in pts.

    Checks symmetry and the triangle inequality for every ordered triple of
    points and prints the result, including the first violation found.
    """
    names = list(pts)
    # symmetry
    sym = all(math.isclose(d(pts[a], pts[b]), d(pts[b], pts[a]), abs_tol=1e-12)
              for a in names for b in names)
    # triangle inequality: d(a,c) <= d(a,b) + d(b,c)
    viol = [(a, b, c) for a in names for b in names for c in names
            if d(pts[a], pts[c]) > d(pts[a], pts[b]) + d(pts[b], pts[c]) + 1e-12]
    print("%-18s symmetric=%s  triangle-inequality violations=%d  first=%s"
          % (name, sym, len(viol), viol[:1]))

# ---------- POINT SETS ----------
P  = {"a": (1, 0), "b": (1, 1), "c": (0, 1), "d": (0.5, 0.5), "e": (2, 0)}
P2 = {"a": (0, 0), "b": (1, 0), "c": (2, 0)}     # collinear — the killer for squared Euclid

# ---------- RUN CHECKS ----------
# Euclidean is a true metric; the next two are expected to show violations.
check_axioms(P2, euclid,          "Euclidean")
check_axioms(P2, sq_euclid,       "Squared Euclidean")
check_axioms(P,  cosine_distance, "Cosine distance")