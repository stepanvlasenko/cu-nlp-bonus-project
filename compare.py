import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression

from evaluate import core, evaluate
from features import combine, nuisance
from formatting import signal, likelihood, adjust
from protocol import cache, data, save, split, threshold, holdouts, blend, raw


def boost(iterations=350, seed=710):
    return CatBoostClassifier(iterations=iterations, learning_rate=0.1, depth=6, random_seed=seed,
                              verbose=False, allow_writing_files=False, thread_count=5)


def inputs(name, d):
    a = {m: cache(name, d, m) for m in ["style", "base", "small", "e5", "judge"]}
    return {"embedding": a["e5"], "judge": a["judge"], "style": a["style"], "features": combine(a),
            "layout": np.array([nuisance(t) for t in d.text]), "language": combine(a)[:, a["style"].shape[1]:]}


def train(method, x, y, tr, test):
    if method == "judge":
        return x[test, 0].astype(float)
    if method == "embedding":
        model = LogisticRegression(C=100, max_iter=1000)
        model.fit(x[tr], y[tr])
        return model.decision_function(x[test])
    model = boost(180 if method == "layout" else 350)
    model.fit(x[tr], y[tr])
    return model.predict(x[test], prediction_type="RawFormulaVal")


def benchmark(name):
    d = data(name)
    y = d.label.to_numpy()
    a = inputs(name, d)
    for method, x in a.items():
        scores, pred = np.zeros((2, len(d)))
        for k in (range(5) if name == "public" else [0]):
            tr, va, te = split(d, k)
            z = train(method, x, y, tr, np.r_[va, te])
            val, scores[te] = z[:len(va)], z[len(va):]
            cut = threshold(y[va], val) if method != "judge" else 0
            pred[te] = scores[te] >= cut
            np.savez(f"work/{name}_{method}_fold{k}.npz", val=val, test=scores[te], threshold=cut)
        ids = np.arange(len(d)) if name == "public" else te
        save(name, method, d.id.iloc[ids], scores[ids], pred[ids])
        print(name, method, core(y[ids], scores[ids], pred[ids]), flush=True)
    if name == "public":
        s = (~pd.read_parquet("public.parquet").text.str.endswith("\n")).astype(int)
        save(name, "ending_diagnostic", d.id, s, s)


def leave_one_out():
    d = data("public")
    y = d.label.to_numpy()
    a = inputs("public", d)
    flags = signal(pd.read_parquet("public.parquet").text)
    rows = []
    for gen, tr, te in holdouts(d):
        preds = {m: train(m, a[m], y, tr, te) for m in ("features", "embedding", "judge", "style")}
        preds["q3_attention"] = raw("q3", gen, "test")
        preds["base_attention"] = raw("eight", gen, "test")
        preds["ensemble"] = blend(preds["q3_attention"], preds["base_attention"], preds["style"])
        preds["adaptive"], _ = adjust(preds["ensemble"], flags[te], likelihood(flags[tr], y[tr]))
        for method, z in preds.items():
            rows.append(dict(generator=gen, method=method, n_llm=int(y[te].sum()), n_human=int((y[te] == 0).sum()),
                             **core(y[te], z, z >= 0)))
        print(gen, round(rows[-2]["tpr_at_fpr_1pct"], 4), flush=True)
    pd.DataFrame(rows).to_csv("results/leave_one_out.csv", index=False)


def summary(name):
    d = data(name)
    if name != "public":
        d = d[d.split == "test"]
    out = Path("results") / name
    stats = []
    for path in sorted(out.glob("*.csv")):
        p = pd.read_csv(path, dtype={"id": str})
        assert p.id.is_unique and set(p.id) == set(d.id) and np.isfinite(p.score).all()
        metric = evaluate(d, p, n_boot=0)
        path.with_suffix(".json").write_text(json.dumps(metric, indent=2, ensure_ascii=False), encoding="utf-8")
        stats.append({"method": path.stem, **{k: v for k, v in metric.items() if not isinstance(v, dict)}})
    table = pd.DataFrame(stats).sort_values("pr_auc", ascending=False)
    table.to_csv(f"results/{name}_metrics.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["benchmark", "logo", "summary"])
    p.add_argument("dataset", nargs="?", default="public")
    args = p.parse_args()
    if args.task == "logo":
        leave_one_out()
    elif args.task == "benchmark":
        benchmark(args.dataset)
    else:
        summary(args.dataset)
