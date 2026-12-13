import numpy as np
import pandas as pd

from compare import boost
from evaluate import core
from features import combine
from protocol import cache, data, save, split, threshold


def main():
    public, pairs, domain, perturb = [data(n) for n in ("public", "pairs", "domain", "perturb")]

    def matrix(name, d):
        return combine({m: cache(name, d, m) for m in ["style", "small", "base"]})

    x = matrix("public", public)
    a = matrix("pairs", pairs)
    other = matrix("domain", domain)
    changed = matrix("perturb", perturb)
    tr, va, te = split(pairs, 0)
    pub = np.flatnonzero(public.fold != 0)
    v = np.flatnonzero(public.fold == 0)
    train_x = np.vstack([x[pub], a[tr]])
    train_y = np.r_[public.label.to_numpy()[pub], pairs.label.to_numpy()[tr]]
    val_x = np.vstack([x[v], a[va]])
    val_y = np.r_[public.label.to_numpy()[v], pairs.label.to_numpy()[va]]
    model = boost()
    model.fit(train_x, train_y)

    def score(arr):
        return model.predict(arr, prediction_type="RawFormulaVal")

    cut = threshold(val_y, score(val_x))
    rows = []
    for name, ids in domain.groupby("dump").indices.items():
        s = score(other[ids])
        rows.append(dict(sample=name, n=len(s), **core(domain.label.to_numpy()[ids], s, s >= cut)))
    for name, features, labels in [("original", a[te], pairs.label.to_numpy()[te]),
                                   ("perturbed", changed, perturb.label.to_numpy())]:
        s = score(features)
        rows.append(dict(sample=name, n=len(s), **core(labels, s, s >= cut)))
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    table.to_csv("results/mixed_training.csv", index=False)
    y = public.label.to_numpy()
    scores, labels = np.zeros((2, len(y)))
    for k in range(5):
        t, calibration, test = split(public, k)
        clf = boost()
        clf.fit(np.vstack([x[t], a[tr]]), np.r_[y[t], pairs.label.to_numpy()[tr]])
        z = clf.predict(x[calibration], prediction_type="RawFormulaVal")
        cut = threshold(y[calibration], z)
        scores[test] = clf.predict(x[test], prediction_type="RawFormulaVal")
        labels[test] = scores[test] >= cut
    save("public", "mixed", public.id, scores, labels)
    print(core(y, scores, labels))


if __name__ == "__main__":
    main()
