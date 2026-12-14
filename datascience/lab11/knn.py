"""Lab 11: nearest-neighbour ranking of houses.

Ranks houses against a query house with Minkowski distances (L1, L2) and
the L-infinity supremum distance, first on the raw attributes and then on
min-max normalised attributes so that price no longer dominates the
distance.
"""

import math
def minkowski(x, y, r):
    """Minkowski distance of order r (r=1 Manhattan, r=2 Euclidean)."""
    return sum(abs(a - b) ** r for a, b in zip(x, y)) ** (1.0 / r)
def supremum(x, y):
    """L-infinity (Chebyshev) distance: the largest single coordinate difference."""
    return max(abs(a - b) for a, b in zip(x, y))
 
houses = {"H1": (5, 2, 9500000), "H2": (10, 3, 18000000), "H3": (10, 4, 21500000),
          "H4": (7, 3, 12000000), "H5": (20, 5, 42000000), "H6": (5, 3, 10500000),
          "H7": (12, 4, 24000000), "H8": (8, 2, 14500000)}
query = (10, 5, 19000000)          
 
def rank(pts, q, dist):
    """Rank the points by distance to query q.

    Returns (key, rounded distance) pairs ordered from nearest to farthest.
    """
    d = sorted((dist(v, q), k) for k, v in pts.items())
    return [(k, round(v, 4)) for v, k in d]
 
print("--- raw attributes ---")
print("L1  :", rank(houses, query, lambda a, b: minkowski(a, b, 1))[:3])
print("L2  :", rank(houses, query, lambda a, b: minkowski(a, b, 2))[:3])
print("Linf:", rank(houses, query, supremum)[:3])
 
# Per-column values of all houses plus the query point.
cols = list(zip(*houses.values(), query))
lo = [min(c) for c in cols]
hi = [max(c) for c in cols]
def minmax(v):
    """Scale a 3-D point to [0, 1] with the per-column ranges computed above."""
    return tuple((v[k] - lo[k]) / (hi[k] - lo[k]) for k in range(3))
# Normalise so that price (millions) cannot dominate area and rooms.
houses_n = {k: minmax(v) for k, v in houses.items()}
query_n = minmax(query)
print("min =", lo, " max =", hi)
print("normalised query =", [round(v, 4) for v in query_n])
print("--- min-max normalised ---")
print("L1  :", rank(houses_n, query_n, lambda a, b: minkowski(a, b, 1))[:3])
print("L2  :", rank(houses_n, query_n, lambda a, b: minkowski(a, b, 2))[:3])
print("Linf:", rank(houses_n, query_n, supremum)[:3])
