from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


def data(name):
    if name == "public":
        d = pd.read_parquet("public.parquet").merge(pd.read_csv("data/folds.csv", dtype={"id": str}), on="id", validate="1:1")
    else:
        d = pd.read_parquet("data/" + name + ".parquet")
    d["text"] = d.text.str.strip()
    return d


def split(d, fold):
    if "fold" in d:
        test = d.fold == fold
        val = d.fold == (fold + 1) % 5
    else:
        test = d.split == "test"
        val = d.split == "val"
    return tuple(np.flatnonzero(m) for m in (~(test | val), val, test))


def threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(1e-12, p + r)
    return float(t[np.argmax(f[:-1])])


def save(name, method, ids, scores, preds):
    folder = Path("results") / name
    folder.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(dict(id=ids, score=scores, pred=np.asarray(preds, dtype=int)))
    assert table.id.is_unique and np.isfinite(table.score).all()
    table.to_csv(folder / f"{method}.csv", index=False)


def cache(name, d, method):
    path = Path(f"work/{name}_{method}.npz")
    if method == "style" and not path.exists():
        from features import features
        np.savez_compressed(path, id=d.id.to_numpy(dtype=str), x=features(d.text))
    with np.load(path) as a:
        assert np.array_equal(a["id"], d.id)
        return a["x"]


WEIGHTS = {"q3": 0.4, "eight": 0.4, "style": 0.2}


def blend(four, eight, style):
    return WEIGHTS["q3"] * four + WEIGHTS["eight"] * eight + WEIGHTS["style"] * style


def raw(name, k, part):
    with np.load(f"work/{name}_triple_{k}.npz") as f:
        return f[part][1:].mean(0).astype(float)


def holdouts(d):
    for gen in sorted(d.generator[d.label == 1].unique()):
        target = d.generator == gen
        held = d.group_id.isin(d.loc[target, "group_id"])
        tr = np.flatnonzero(~held & (d.fold != 0))
        te = np.flatnonzero(target | ((d.label == 0) & (d.fold == 0)))
        assert set(d.group_id.iloc[tr]).isdisjoint(d.group_id.iloc[te])
        yield gen, tr, te
