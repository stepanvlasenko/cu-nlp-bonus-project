from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from compare import inputs, train
from evaluate import core
from protocol import data, split, threshold, blend


def controls():
    d = data("pairs")
    assert d.id.is_unique and d.text.str.strip().str.lower().is_unique
    assert (d.groupby("group_id").label.agg(["size", "sum"]).to_numpy() == [2, 1]).all()
    for col in ["group_id", "url", "source_id"]:
        assert d.groupby(col).split.nunique().max() == 1
    assert d.groupby("group_id").lang.nunique().max() == 1
    h = HashingVectorizer(n_features=2 ** 22, ngram_range=(3, 3), alternate_sign=False, binary=True)
    x = h.transform(d.text)
    coo = (x @ x.T).tocoo()
    cross = d.split.to_numpy()[coo.row] != d.split.to_numpy()[coo.col]
    print("cross", int(((coo.data >= 0.82) & cross).sum()))
    assert not ((coo.data >= 0.82) & cross).any()
    d["markdown"] = d.text.str.contains(r"(?m)^\s*(?:#{1,6}\s|[+*-]\s|\d+\.\s)|\*\*|\]\(")
    d["lists"] = d.text.str.contains(r"(?m)^\s*(?:[*-]|\d+[.)])\s+")
    d["newline"] = d.text.str.endswith("\n")
    d["ru"] = d.lang.eq("ru")
    d["lines"] = d.text.str.count("\n") / d.length * 1000
    tab = d.groupby(["split", "label"]).agg(n=("id", "size"), length=("length", "median"), avg=("length", "mean"),
                                          ru=("ru", "mean"), markdown=("markdown", "mean"), lists=("lists", "mean"),
                                          lines=("lines", "mean"), trailing_lf=("newline", "mean"))
    tab.to_csv("results/controls.csv")
    d[d.label == 1].groupby(["generator", "kind", "lang", "split"]).size().unstack().to_csv("results/composition.csv")
    print(tab.round(3).to_string())


def transfer():
    d = data("public")
    y = d.label.to_numpy()
    a = inputs("public", d)
    train_ids = np.flatnonzero(d.fold != 0)
    val_ids = np.flatnonzero(d.fold == 0)
    clean = data("pairs")
    clean = clean[clean.split == "test"].reset_index(drop=True)
    perturb = data("perturb")
    assert set(perturb.original_id) == set(clean.id)
    same = clean.set_index("id").loc[perturb.original_id].text.to_numpy() == perturb.text.to_numpy()
    print("unchanged", int(same.sum()), len(same))
    domain = data("domain")
    blocks = {}
    for name in ["pairs", "perturb", "domain"]:
        frame = data(name)
        extra = inputs(name, frame)
        if name == "pairs":
            extra = {k: v[frame.split == "test"] for k, v in extra.items()}
        blocks[name] = extra
    rows = []
    changes = []
    methods = {}
    for method in ("features", "embedding", "judge", "style"):
        x = np.concatenate([a[method]] + [v[method] for v in blocks.values()])
        z = train(method, x, y, train_ids, np.r_[val_ids, np.arange(len(y), len(x))])
        methods[method] = np.split(z, np.cumsum([len(val_ids), len(clean), len(perturb)]))
    with np.load("work/q3_transfer.npz") as q, np.load("work/eight_transfer.npz") as b:
        keys = ("val", "original", "perturbed", "domain")
        methods["ensemble"] = [blend(q[key], b[key], style) for key, style in zip(keys, methods["style"])]
    for method, (val, base, adv, out) in methods.items():
        cut = threshold(y[val_ids], val) if method != "judge" else 0
        for kind, idx in domain.groupby("dump").indices.items():
            rows.append(dict(method=method, sample=kind, n=len(idx),
                             **core(domain.label.to_numpy()[idx], out[idx], out[idx] >= cut)))
        aligned = pd.Series(base, index=clean.id).loc[perturb.original_id].to_numpy()
        for kind, idx in perturb.groupby("kind").indices.items():
            before = aligned[idx] >= cut
            after = adv[idx] >= cut
            changes.append(dict(method=method, change=kind, n=len(idx), identical=int(same[idx].sum()),
                                positive_before=before.mean(), positive_after=after.mean(),
                                delta=after.mean() - before.mean(), flips=np.mean(before != after)))
        for title, subset, s in [("original", clean, base), ("perturbed", perturb, adv)]:
            rows.append(dict(method=method, sample=title, n=len(subset), **core(subset.label.to_numpy(), s, s >= cut)))
    pd.DataFrame(changes).to_csv("results/changes.csv", index=False)
    pd.DataFrame(rows).to_csv("results/transfer.csv", index=False)
    print(pd.DataFrame(changes).round(3).to_string(index=False))


def errors():
    d = data("public")
    scores = pd.read_csv("results/public/ensemble.csv", dtype={"id": str})
    d = d.merge(scores, on="id", validate="1:1")
    rows = []
    for label in [0, 1]:
        subset = d[(d.label == label) & (d.pred != label)]
        for lang in ["ru", "en"]:
            ex = subset[subset.lang == lang].sort_values("score", ascending=bool(label)).head(4)
            for item in ex.itertuples():
                rows.append(dict(id=item.id, label=label, generator=item.generator, score=item.score,
                                 pred=item.pred, lang=item.lang, length=item.length))
    pd.DataFrame(rows).to_csv("results/errors.csv", index=False)


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    controls()
    transfer()
    errors()
