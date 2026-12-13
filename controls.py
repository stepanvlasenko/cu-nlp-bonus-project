import re

import numpy as np
import pandas as pd

from compare import train
from evaluate import core
from features import features, nuisance
from protocol import data, split, threshold


def flatten(t):
    return " ".join(re.sub(r"[#>*_|\x60~\\]", " ", t).split())


def matched(d):
    t = d.text.map(flatten)
    out = t.tolist()
    for i, j in d.groupby("group_id").indices.values():
        n = min(len(out[i]), len(out[j]))
        while n and (out[i][n - 1].isspace() or out[j][n - 1].isspace()):
            n -= 1
        out[i], out[j] = out[i][:n], out[j][:n]
    return out


def main():
    d = data("pairs")
    y = d.label.to_numpy()
    tr, va, te = split(d, 0)
    records = []
    for mode, texts in [("raw", list(d.text)), ("matched", matched(d))]:
        layout = np.array([nuisance(t) for t in texts])
        language = d.lang.eq("ru").to_numpy(dtype=float)
        if mode == "matched":
            assert (pd.Series(list(map(len, texts))).groupby(d.group_id).nunique() == 1).all()
        for name, x in [("length_language", np.column_stack([layout[:, 0], language])),
                        ("layout", layout), ("style", features(texts))]:
            z = train("style" if name == "style" else "layout", x, y, tr, np.r_[va, te])
            val, test = z[:len(va)], z[len(va):]
            cut = threshold(y[va], val)
            records.append(dict(version=mode, method=name, **core(y[te], test, test >= cut)))
    result = pd.DataFrame(records)
    result.to_csv("results/matched.csv", index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
