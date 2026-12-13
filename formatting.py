import numpy as np
from sklearn.metrics import roc_auc_score


def signal(texts):
    return np.fromiter((not t.endswith(("\n", "\r")) for t in texts), dtype=np.int64)


def likelihood(x, y):
    p = [(np.bincount(x[y == label], minlength=2) + 1) / ((y == label).sum() + 2) for label in (0, 1)]
    return np.log(p[1] / p[0]).tolist()


def adjust(s, x, ratios):
    counts = np.bincount(x, minlength=2)
    if counts.min() < 5:
        return s, 0.
    concordance = roc_auc_score(x, s)
    weight = max(0., 2 * concordance - 1) ** 2
    return s + weight * np.asarray(ratios)[x], float(weight)
