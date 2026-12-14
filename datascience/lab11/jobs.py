"""Lab 11 Case Study 4: ranking job candidates against a job description.

Combines per-attribute similarities (nominal, ordinal, numeric and
asymmetric binary) with the weighted combination formula of Algorithm 2.1
and ranks the candidates with equal weights and with education-heavy
weights.
"""

# ============================================================
# CASE STUDY 4: Matching job candidates (mixed attribute types)
# ============================================================

# ---------- DATA ----------
edu = {"Matric": 0, "Intermediate": 1, "Bachelors": 2, "Masters": 3, "PhD": 4}

cands = {
    "K1": {"city": "Lahore",    "edu": "Bachelors",    "exp": 3, "skills": (1, 1, 0)},
    "K2": {"city": "Islamabad", "edu": "Masters",      "exp": 6, "skills": (1, 1, 1)},
    "K3": {"city": "Lahore",    "edu": "Masters",      "exp": 4, "skills": (1, 0, 0)},
    "K4": {"city": "Karachi",   "edu": "PhD",          "exp": 8, "skills": (1, 0, 1)},
    "K5": {"city": "Lahore",    "edu": "Intermediate", "exp": 1, "skills": (0, 1, 0)},
    "K6": {"city": None,        "edu": "Masters",      "exp": 5, "skills": (1, 1, 0)},
}
job = {"city": "Lahore", "edu": "Masters", "exp": 5, "skills": (1, 1, 0)}
exp_range = 8 - 1   # max exp - min exp

# ---------- STEP 1: PER-ATTRIBUTE SIMILARITY + DELTA ----------
def sims(a, b):
    """Return list of (similarity, delta) pairs, one per attribute."""
    out = []

    # 1. City: nominal. Missing -> delta = 0 (drop attribute)
    if a["city"] is None or b["city"] is None:
        out.append((0.0, 0))
    else:
        out.append((1.0 if a["city"] == b["city"] else 0.0, 1))

    # 2. Education: ordinal. 1 - |rank diff| / (max rank)
    out.append((1 - abs(edu[a["edu"]] - edu[b["edu"]]) / 4, 1))

    # 3. Experience: numeric. 1 - |diff| / range
    out.append((1 - abs(a["exp"] - b["exp"]) / exp_range, 1))

    # 4-6. Skills: asymmetric binary. Both 0 -> delta = 0
    for sa, sb in zip(a["skills"], b["skills"]):
        out.append((1.0 if sa == sb else 0.0,
                    0 if (sa == 0 and sb == 0) else 1))

    return out

# ---------- STEP 2: COMBINE (Algorithm 2.1) ----------
def combined(a, b, w):
    """Weighted similarity of two records over their attributes.

    Implements the combination step of Algorithm 2.1: the numerator sums
    w * delta * sim and the denominator sums w * delta, so attributes marked
    as missing (delta = 0) drop out of both sums.
    """
    p = sims(a, b)
    num = sum(wi * d * s for wi, (s, d) in zip(w, p))
    den = sum(wi * d       for wi, (s, d) in zip(w, p))
    return num / den

# ---------- STEP 3: SCORE + RANK ----------
equal    = [1, 1, 1, 1, 1, 1]
weighted = [1, 4, 1, 1, 1, 1]   # education x4

print("candidate  equal-weights  weighted(edu x4)")
for k, c in cands.items():
    print("%-9s %12.4f %14.4f" % (k,
                                  combined(job, c, equal),
                                  combined(job, c, weighted)))

# Negate the score so that the best candidate comes first.
r1 = sorted(cands, key=lambda k: -combined(job, cands[k], equal))
r2 = sorted(cands, key=lambda k: -combined(job, cands[k], weighted))
print("ranking (equal)   :", r1)
print("ranking (weighted):", r2)