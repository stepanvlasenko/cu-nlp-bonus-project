import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from collect import domain, normkey

SEED = 710


def groups(d):
    root = np.arange(len(d))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    def join(a, b):
        root[find(a)] = find(b)

    for values in [d.url.map(domain), d.text.map(normkey)]:
        first = {}
        for i, v in enumerate(values):
            join(i, first.setdefault(v, i))
    vectorizer = HashingVectorizer(ngram_range=(3, 3), binary=True, alternate_sign=False, n_features=2 ** 22)
    x = vectorizer.transform(d.text.str[:20000])
    sim = (x @ x.T).tocoo()
    selected = (sim.data >= 0.82) & (sim.row < sim.col)
    for i, j in zip(sim.row[selected], sim.col[selected]):
        join(i, j)
    return [d.id.iloc[find(i)] for i in range(len(d))], int(selected.sum())


def main():
    Path("data").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    d = pd.read_parquet("public.parquet")
    assert d.id.is_unique and d.text.notna().all()
    tail = d.text.str.endswith("\n")
    d["text"] = d.text.str.strip()
    d["group_id"], neighbors = groups(d)
    d["fold"] = -1
    for fold, (_, ids) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(d, d.generator, d.group_id)):
        d.loc[ids, "fold"] = fold
    assert (d.fold >= 0).all() and d.groupby("group_id").fold.nunique().max() == 1
    d[["id", "group_id", "fold"]].to_csv("data/folds.csv", index=False)
    audit = dict(n=len(d), unique=d.text.nunique(), groups=d.group_id.nunique(), neighbors=neighbors,
                 endings=pd.crosstab(d.generator, tail).to_dict(), labels=pd.crosstab(d.generator, d.lang).to_dict(),
                 folds=pd.crosstab(d.generator, d.fold).to_dict())
    Path("results/audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(audit)
    d[["id", "text"]].to_json("work/clean.jsonl", orient="records", lines=True, force_ascii=False)
    pd.read_parquet("public.parquet")[["id", "text"]].to_json("work/public.jsonl", orient="records", lines=True, force_ascii=False)


if __name__ == "__main__":
    Path("work").mkdir(exist_ok=True)
    main()
