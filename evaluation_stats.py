"""Statistics of the blind clinical evaluation (80 images, 2 evaluators).

Reproduces the numbers of the Results section from the confusion matrices.
Rows are the true class and columns are the answer of the evaluator.
Stage order: NF, TF, DCA, PA. Origin order: real, synthetic.
Run with: python evaluation_stats.py
"""
import numpy as np
from scipy.stats import binomtest, fisher_exact, norm

# Stage task (4 classes, 20 images per class, real + synthetic together)
E1 = np.array([[20, 0, 0, 0], [1, 16, 3, 0], [0, 0, 16, 4], [0, 0, 8, 12]])
E2 = np.array([[14, 2, 4, 0], [1, 9, 10, 0], [0, 1, 18, 1], [0, 0, 0, 20]])
# Origin task (40 real, 40 synthetic)
O1 = np.array([[31, 9], [18, 22]])
O2 = np.array([[35, 5], [21, 19]])
# Stage correct in the real and in the synthetic images (out of 40 each)
STAGE_REAL = 34
STAGE_SYNTH = {"E1": 30, "E2": 27}


def kappa(M, w=None):
    M = M.astype(float)
    n = M.sum()
    k = M.shape[0]
    P = M / n
    r, c = P.sum(1), P.sum(0)
    i, j = np.indices((k, k))
    if w is None:
        W = (i != j).astype(float)
    elif w == "lin":
        W = np.abs(i - j) / (k - 1)
    else:
        W = ((i - j) / (k - 1)) ** 2
    po = (W * P).sum()
    pe = (W * np.outer(r, c)).sum()
    return 1 - po / pe


def mae(M):
    k = M.shape[0]
    i, j = np.indices((k, k))
    return (np.abs(i - j) * M).sum() / M.sum()


def wilson(x, n, z=1.96):
    p = x / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def newcombe(x1, n1, x2, n2):
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson(x1, n1)
    l2, u2 = wilson(x2, n2)
    d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def prf(M):
    """Precision, recall and F1 per class and macro average, and accuracy."""
    tp = np.diag(M).astype(float)
    P = tp / M.sum(0)
    R = tp / M.sum(1)
    F = 2 * P * R / (P + R)
    return P, R, F, tp.sum() / M.sum()


rng = np.random.default_rng(2026)


def boot(M, f, B=10000):
    n = int(M.sum())
    p = (M / M.sum()).ravel()
    out = []
    for _ in range(B):
        s = rng.multinomial(n, p).reshape(M.shape)
        try:
            out.append(f(s))
        except Exception:
            pass
    return np.percentile(out, [2.5, 97.5])


print("== STAGE TASK ==")
for name, M in [("E1 stage", E1), ("E2 stage", E2)]:
    acc = np.trace(M) / M.sum()
    lo, hi = wilson(np.trace(M), M.sum())
    P, R, F, _ = prf(M)
    print(name, "acc", acc, "Wilson CI", round(lo * 100, 1), round(hi * 100, 1),
          "macro F1", round(F.mean(), 3), "kappa", round(kappa(M), 3),
          "lin", round(kappa(M, "lin"), 3), "quad", round(kappa(M, "quad"), 3), "MAE", mae(M))
    for lab, f in [("kappa", kappa), ("lin", lambda s: kappa(s, "lin")),
                   ("quad", lambda s: kappa(s, "quad")), ("MAE", mae)]:
        print("  CI", lab, np.round(boot(M, f), 3))

print("== ORIGIN TASK ==")
for name, M in [("E1 origin", O1), ("E2 origin", O2)]:
    n = int(M.sum())
    x = int(np.trace(M))
    lo, hi = wilson(x, n)
    P, R, F, acc = prf(M)
    bt = binomtest(x, n, 0.5, alternative="greater").pvalue
    print(name, "acc", round(acc, 3), "Wilson CI", round(lo * 100, 1), round(hi * 100, 1),
          "binomial p", round(bt, 3), "kappa", round(kappa(M), 3), "CI", np.round(boot(M, kappa), 3))
    print("  P", np.round(P, 3), "R", np.round(R, 3), "F1", np.round(F, 3),
          "macro P/R/F1", round(P.mean(), 3), round(R.mean(), 3), round(F.mean(), 3))
    H = M[1, 1] / M[1].sum()   # synthetic called synthetic
    Fa = M[0, 1] / M[0].sum()  # real called synthetic
    d = norm.ppf(H) - norm.ppf(Fa)
    c = -(norm.ppf(H) + norm.ppf(Fa)) / 2
    print("  H", H, "F", Fa, "d'", round(d, 2), "c", round(c, 2))

print("== STAGE ACCURACY, REAL VS SYNTHETIC ==")
for name in ("E1", "E2"):
    xs = STAGE_SYNTH[name]
    d, lo, hi = newcombe(STAGE_REAL, 40, xs, 40)
    p = fisher_exact([[STAGE_REAL, 40 - STAGE_REAL], [xs, 40 - xs]])[1]
    print(name, "real", STAGE_REAL, "/40 vs synth", xs, "/40 diff", round(d, 3),
          "CI", round(lo, 3), round(hi, 3), "Fisher p", round(p, 3))
