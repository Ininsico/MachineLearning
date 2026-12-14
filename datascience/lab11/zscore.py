"""Lab 11 homework: correlation matrix between city sales series.

Same code as correlation.py: Pearson correlation computed from scratch
with the sample (n-1) convention, plus a correlation-vs-Euclidean
contrast. The module name suggests z-score standardisation, but no
z-score is computed here.
"""

# ============================================================
# HOMEWORK 2: Correlation between store sales
# ============================================================
import math

# ---------- DATA ----------
sales = {
    "Lahore":    [10, 12, 14, 13, 16, 18, 17, 20],
    "Karachi":   [20, 24, 28, 26, 32, 36, 34, 40],
    "Islamabad": [30, 27, 25, 26, 22, 20, 21, 18],
    "Peshawar":  [15, 15, 16, 14, 17, 16, 15, 17],
}

# ---------- CORRELATION FROM SCRATCH (n-1) ----------
def correlation(x, y):
    """Pearson correlation coefficient using the sample (n-1) convention."""
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y)) / (n - 1)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x) / (n - 1))
    sy = math.sqrt(sum((b - my) ** 2 for b in y) / (n - 1))
    return cov / (sx * sy)

# ---------- EUCLIDEAN (reused from HW1) ----------
def euclid(x, y):
    """Euclidean distance between two equally long vectors."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(x, y)))

# ---------- PRINT CORRELATION MATRIX ----------
cities = list(sales)
print("         " + "".join("%11s" % c for c in cities))
for a in cities:
    print("%-9s" % a + "".join("%11.3f" % correlation(sales[a], sales[b])
                               for b in cities))

# ---------- CONTRAST: CORRELATION vs EUCLIDEAN ----------
# Correlation ignores scale and offset while Euclidean does not: two cities
# can correlate perfectly yet sit far apart in absolute sales.
print("Euclidean(Lahore, Karachi) =",
      round(euclid(sales["Lahore"], sales["Karachi"]), 3),
      " Euclidean(Lahore, Peshawar) =",
      round(euclid(sales["Lahore"], sales["Peshawar"]), 3))