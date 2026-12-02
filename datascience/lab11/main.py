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
    return [1 if it in basket else 0 for it in item_list]

B = {k: to_binary(v, items) for k, v in baskets.items()}

def counts(x, y):
    f11 = sum(1 for a, b in zip(x, y) if a == 1 and b == 1)
    f00 = sum(1 for a, b in zip(x, y) if a == 0 and b == 0)
    f10 = sum(1 for a, b in zip(x, y) if a == 1 and b == 0)
    f01 = sum(1 for a, b in zip(x, y) if a == 0 and b == 1)
    return f11, f10, f01, f00

def smc(x, y):
    f11, f10, f01, f00 = counts(x, y)
    return (f11 + f00) / len(x)

ck = list(B)

def show_b(title, f, Bm):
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

print("C5 vs C6 with 8 items : SMC = %.3f" % smc(B["C5"], B["C6"]))
print("C5 vs C6 with 18 items: SMC = %.3f" % smc(B2["C5"], B2["C6"]))