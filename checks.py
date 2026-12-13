import numpy as np
import pandas as pd

from evaluate import core
from protocol import blend, cache, data, raw, save, split, threshold


def extra_scores():
    d = data("public")
    pairs = data("pairs")
    x = cache("pairs", pairs, "e5")
    sim = (x[::2] * x[1::2]).sum(1)
    filtered = pairs.iloc[::2][["group_id", "lang", "split", "kind"]].copy()
    filtered["similarity"] = sim
    filtered["added"] = (filtered["split"] == "train") & (sim >= 0.9)
    filtered.to_csv("results/pair_similarity.csv", index=False)
    y = d.label.to_numpy()
    for name in ("prefix", "more"):
        s, p = np.zeros((2, len(d)))
        for k in range(5):
            _, va, te = split(d, k)
            if name == "prefix":
                val, test = [raw("q3_head", k, part) for part in ("val", "test")]
            else:
                val, test = [0.5 * (raw("q3_more", k, part) + raw("eight_more", k, part)) for part in ("val", "test")]
            s[te] = test
            p[te] = test >= threshold(y[va], val)
        save("public", name, d.id, s, p)
        print(name, core(y, s, p))
    _, va, te = split(pairs, 0)
    with np.load("work/pairs_style_fold0.npz") as styles:
        val, test = [blend(raw("q3_pairs", 0, part), raw("eight_pairs", 0, part), styles[part])
                     for part in ("val", "test")]
    cut = threshold(pairs.label.to_numpy()[va], val)
    save("pairs", "ensemble", pairs.id.iloc[te], test, test >= cut)
    print("pairs", core(pairs.label.to_numpy()[te], test, test >= cut))


if __name__ == "__main__":
    extra_scores()
