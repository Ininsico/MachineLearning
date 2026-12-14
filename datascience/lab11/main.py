"""Lab 11: market-basket similarity with the Simple Matching Coefficient.

Encodes six shopping baskets as binary vectors over a fixed item list,
prints the pairwise SMC matrix and demonstrates that adding items nobody
bought inflates SMC even though the baskets themselves did not change.
"""

items = ["bread", "milk", "eggs", "butter", "tea", "sugar", "rice", "soap"]

baskets = {
    "C1": ["bread", "milk", "eggs", "butter"],
    "C2": ["bread", "milk", "tea", "sugar"],
    "C3": ["tea", "sugar", "rice"],
    "C4": ["bread", "butter", "eggs"],
    "C5": ["rice", "soap"],
    "C6": ["milk", "tea", "sugar"],
}

def to_binary(basket, item_list):
    """Encode a basket as a 0/1 vector over item_list."""
    return [1 if it in basket else 0 for it in item_list]

B = {k: to_binary(v, items) for k, v in baskets.items()}

def counts(x, y):
    """Return the contingency counts f11, f10, f01, f00 of two binary vectors."""
    # f11 = in both, f10/f01 = in one only, f00 = in neither.
    f11 = sum(1 for a, b in zip(x, y) if a == 1 and b == 1)
    f00 = sum(1 for a, b in zip(x, y) if a == 0 and b == 0)
    f10 = sum(1 for a, b in zip(x, y) if a == 1 and b == 0)
    f01 = sum(1 for a, b in zip(x, y) if a == 0 and b == 1)
    return f11, f10, f01, f00

def smc(x, y):
    """Simple Matching Coefficient: (f11 + f00) / number of attributes."""
    f11, f10, f01, f00 = counts(x, y)
    return (f11 + f00) / len(x)

ck = list(B)

def show_b(title, f, Bm):
    """Print the pairwise matrix of similarity function f over the baskets Bm."""
    print(title)
    print("     " + "".join("%7s" % k for k in ck))
    for a in ck:
        print("%-5s" % a + "".join("%7.3f" % f(Bm[a], Bm[b]) for b in ck))

show_b("SMC:", smc, B)

best = max(((smc(B[a], B[b]), a, b)
            for i, a in enumerate(ck) for b in ck[i + 1:]))
print("most similar pair by SMC :", best[1], best[2], round(best[0], 3))

big_items = items + ["item%d" % k for k in range(1, 11)]   # 10 extra items nobody bought
B2 = {k: to_binary(v, big_items) for k, v in baskets.items()}

# SMC counts agreements on absent items, so padding the item list with
# products nobody bought pushes the coefficient up.
print("C5 vs C6 with 8 items : SMC = %.3f" % smc(B["C5"], B["C6"]))
print("C5 vs C6 with 18 items: SMC = %.3f" % smc(B2["C5"], B2["C6"]))