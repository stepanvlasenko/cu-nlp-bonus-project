import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import features
from formatting import signal, adjust
from predict import load_input
from protocol import data, split


def prediction(path, ids):
    p = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    assert p.columns.tolist() == ["id", "score", "pred"]
    assert p.id.is_unique and set(p.id) == set(ids)
    assert np.isfinite(p.score).all() and set(p.pred) <= {0, 1}


def main():
    public = data("public")
    assert len(public) == 4113 and public.label.sum() == 993
    for fold in range(5):
        sets = [set(public.group_id.iloc[idx]) for idx in split(public, fold)]
        assert len(set.union(*sets)) == sum(map(len, sets))
    a = features(["", "a", "текст\n", "a" * 650000, "漢字", "0123", "текст"])
    assert np.isfinite(a).all() and np.array_equal(a[2], a[-1])
    s = np.arange(30, dtype=float)
    for x in [signal(["\n"] * 30), signal(["a"] * 30), signal(["\n"] * 2 + ["x"] * 28)]:
        assert np.array_equal(adjust(s, x, [-4, 4])[0], s)
    print("input, folds, features")
    pairs = data("pairs")
    assert pairs.id.is_unique and pairs.group_id.nunique() * 2 == len(pairs)
    assert (pairs.groupby("group_id").split.nunique() == 1).all()
    assert pairs[pairs.label == 1].generator.nunique() >= 3
    assert (pairs[pairs.label == 1].groupby(["kind", "generator", "lang"]).split.nunique() == 3).all()
    assert pairs.groupby(["split", "lang"]).label.mean().eq(0.5).all()
    assert len(set(pairs.url) & set(public.url)) == 0
    source = data("sources")
    crawl = pd.read_parquet("data/crawl_index.parquet")
    domains = {hashlib.sha256(v.encode()).hexdigest() for v in source.domain}
    urls = {hashlib.sha256(v.encode()).hexdigest() for v in public.url}
    assert set(crawl.domain_hash).isdisjoint(domains) and set(crawl.digest).isdisjoint(source.digest)
    assert not set(crawl.url_hash) & urls
    print("paired corpus and external sampling")
    for d, name in [(public, "public"), (pairs[pairs.split == "test"], "pairs")]:
        tab = pd.read_csv(f"results/{name}_metrics.csv")
        assert {"tfidf", "embedding", "features", "judge"}.issubset(tab.method)
        for method in tab.method:
            prediction(f"results/{name}/{method}.csv", d.id)
    cc = pd.read_csv("cc_share.csv")
    assert cc.columns.tolist() == ["year", "lang", "domain", "n_docs", "raw_share", "corrected_share", "ci_low", "ci_high"]
    assert not cc.duplicated(["year", "lang", "domain"]).any() and not cc.isna().any().any()
    assert cc.domain.nunique() == 11 and cc.lang.nunique() == 2 and cc.year.nunique() == 7
    assert cc[cc.domain == "all"].n_docs.sum() == len(crawl)
    assert (cc.ci_low <= cc.corrected_share).all() and (cc.corrected_share <= cc.ci_high).all()
    assert cc.iloc[:, 4:].ge(0).all().all() and cc.iloc[:, 4:].le(1).all().all()
    holdout = pd.read_csv("results/leave_one_out.csv")
    neural = holdout[holdout.method == "ensemble"]
    assert neural.generator.nunique() == len(neural) == 6 and neural.n_llm.sum() == public.label.sum()
    assert neural.n_human.eq(((public.fold == 0) & (public.label == 0)).sum()).all()
    config = json.loads(Path("weights/config.json").read_text())
    assert np.isclose(sum(config["weights"].values()), 1)
    folds = pd.read_csv("results/validation.csv")
    v = folds[folds.method == "ensemble"].set_index("fold").threshold
    assert np.isclose(config["threshold"], v.median())
    preds = pd.read_csv("results/public/ensemble.csv", dtype={"id": str}).set_index("id").loc[public.id]
    cuts = public.fold.map(v).to_numpy()
    assert np.array_equal(preds.pred.to_numpy(), preds.score.to_numpy() >= cuts)
    sensitivity = pd.read_csv("results/format_sensitivity.csv")
    assert sensitivity[sensitivity.scenario.isin(["stripped", "uniform_newline"])].weight.eq(0).all()
    print("scores, research metrics, thresholds, intervals")
    prediction("results/final/sample.csv", load_input("sample_input.jsonl")[0])
    for name in ["predictions", "clean"]:
        prediction(f"results/final/{name}.csv", public.id)
    bench = json.loads(Path("results/final/benchmark.json").read_text())
    assert bench["changed"] == 0 and bench["max_difference"] <= 1e-3
    assert bench["gpu_count"] == 1 and max(bench["seconds"], bench["repeat_seconds"]) <= 1800
    assert bench["peak_process_mib"] < 64 * 1024
    for path in ["q3.safetensors", "eight.safetensors", "style.cbm", "config.json", "crawl.cbm"]:
        assert (Path("weights") / path).stat().st_size
    for entry in Path("weights/SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = entry.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
    print("weights, sample, full data, repeatability, time and memory")


if __name__ == "__main__":
    main()
