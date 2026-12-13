import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from compare import boost
from evaluate import core
from formatting import signal, likelihood, adjust
from protocol import cache, data, save, split, threshold, WEIGHTS, blend, raw


def baseline(y, va, k):
    cat = np.load(f"work/public_features_fold{k}.npz")
    net = np.load(f"work/tuned_{k}.npz")
    grid = np.arange(0, 1.01, 0.125)
    ap = [average_precision_score(y[va], w * net["val"] + (1 - w) * cat["val"]) for w in grid]
    w = grid[np.argmax(ap)]
    return [w * net[part] + (1 - w) * cat[part] for part in ("val", "test")]


def models(k, part, base):
    q3 = raw("q3", k, part)
    eight = raw("eight", k, part)
    with np.load(f"work/public_style_fold{k}.npz") as f:
        style = f[part]
    return {"e5_mix": base, "q3_attention": q3, "base_attention": eight,
            "both": 0.5 * (q3 + eight), "ensemble": blend(q3, eight, style)}


def selection():
    d = data("public")
    y = d.label.to_numpy()
    x = signal(pd.read_parquet("public.parquet").text)
    variants = {"original": x, "stripped": np.ones_like(x), "uniform_newline": np.zeros_like(x),
                "shuffled": np.random.default_rng(710).permutation(x), "reversed": 1 - x}
    for percent in (5, 15, 30):
        variants[f"flipped_{percent}"] = x ^ (np.random.default_rng(710).random(len(x)) < percent / 100)
    rows, folds, cuts = [], [], []
    outputs = {}
    for k in range(5):
        tr, va, te = split(d, k)
        v, t = baseline(y, va, k)
        val, test = models(k, "val", v), models(k, "test", t)
        for name, s in test.items():
            cut = threshold(y[va], val[name])
            if name not in outputs:
                outputs[name] = np.zeros((2, len(d)))
            outputs[name][:, te] = [s, s >= cut]
            folds.append(dict(method=name, fold=k, threshold=cut, validation_ap=average_precision_score(y[va], val[name]),
                              **core(y[te], s, s >= cut)))
        score = test["ensemble"]
        cut = threshold(y[va], val["ensemble"])
        cuts.append(cut)
        for name, mask in variants.items():
            z, strength = adjust(score, mask[te], likelihood(x[tr], y[tr]))
            rows.append(dict(fold=k, scenario=name, weight=strength, **core(y[te], z, z >= cut)))
            if name == "original":
                if "adaptive" not in outputs:
                    outputs["adaptive"] = np.zeros((2, len(d)))
                outputs["adaptive"][:, te] = [z, z >= cut]
    for name, (s, p) in outputs.items():
        save("public", name, d.id, s, p)
        print(name, core(y, s, p))
    pd.DataFrame(folds).to_csv("results/validation.csv", index=False)
    pd.DataFrame(rows).to_csv("results/format_sensitivity.csv", index=False)
    config = {"format_likelihood": likelihood(x, y), "weights": WEIGHTS, "threshold": float(np.median(cuts))}
    Path("weights").mkdir(exist_ok=True)
    Path("weights/config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(config)
    model = boost()
    model.fit(cache("public", d, "style"), y)
    model.save_model("weights/style.cbm")


if __name__ == "__main__":
    selection()
