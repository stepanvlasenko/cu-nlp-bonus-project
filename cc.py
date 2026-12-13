import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from compare import boost
from features import combine, features

TOPICS = {
    "culture": "art music books movies theatre entertainment искусство культура кино музыка литература",
    "science": "school education university science academic research образование наука университет учеба",
    "commerce": "shopping online store product goods price доставка магазин покупки товары цена",
    "economy": "business finance companies banking jobs management экономика бизнес финансы карьера",
    "health": "health medical doctor disease medicine health care здоровье медицина врач лечение",
    "technology": "software hardware internet computer engineering программы компьютер технологии техника",
    "sport": "sports competition team players football фитнес спорт футбол соревнования",
    "society": "politics government rights law society news общество государство законы политика",
    "home": "family children home housing relationships семья жильё дом дети отношения",
    "travel": "places tourism transportation cars hotel recreation путешествия транспорт автомобили отдых",
    "nature": "animals environment weather biology природа животные экология климат",
    "food": "recipes food cooking restaurants restaurant kitchen еда рецепты кулинария кухня"
}


def encode():
    from encoders import extract
    d = pd.read_parquet("work/crawls.parquet")
    pairs = pd.read_parquet("data/pairs.parquet")
    docs = pd.concat([pairs, d], ignore_index=True)
    view = docs.text.str.strip().str[:520].str.strip().tolist()
    Path("work").mkdir(exist_ok=True)
    if not Path("work/topics.csv").exists():
        emb = extract(d.text.tolist(), "e5")
        topic = extract(list(TOPICS.values()), "e5")
        idx = ((emb - emb.mean(0)) @ (topic - topic.mean(0)).T).argmax(1)
        pd.DataFrame(dict(id=d.id, topic=np.asarray(list(TOPICS))[idx])).to_csv("work/topics.csv", index=False)
    for name in ["base", "small"]:
        path = Path(f"work/crawl_{name}.npz")
        if not path.exists():
            np.savez_compressed(path, id=docs.id.to_numpy(dtype=str), x=extract(view, name))


def build_matrix():
    d = pd.read_parquet("work/crawls.parquet")
    pairs = pd.read_parquet("data/pairs.parquet")
    docs = pd.concat([pairs, d], ignore_index=True)
    view = docs.text.str.strip().str[:520].str.strip().tolist()
    d = d.merge(pd.read_csv("work/topics.csv"), on="id", validate="1:1")
    a = {"style": features(view)}
    for m in ["base", "small"]:
        with np.load(f"work/crawl_{m}.npz") as f:
            assert np.array_equal(docs.id, f["id"])
            a[m] = f["x"]
    x = combine(a)
    np.savez_compressed("data/cc_features.npz", id=docs.id.to_numpy(dtype=str), x=x, topic=d.topic.to_numpy(dtype=str))


def fit():
    if not Path("data/cc_features.npz").exists():
        build_matrix()
    d = pd.read_parquet("data/crawl_index.parquet")
    pairs = pd.read_parquet("data/pairs.parquet")
    with np.load("data/cc_features.npz") as features_file:
        assert np.array_equal(pd.concat([pairs.id, d.id]).to_numpy(), features_file["id"])
        x = features_file["x"]
        d["topic"] = features_file["topic"]
    train = np.flatnonzero(pairs.split.eq("train"))
    model = boost(250)
    model.fit(x[train], pairs.label.iloc[train])
    model.save_model("weights/crawl.cbm")
    s = model.predict(x, prediction_type="RawFormulaVal")
    pairs["score"] = s[:len(pairs)]
    d["score"] = s[len(pairs):]
    pairs[["id", "group_id", "lang", "split", "label", "score"]].to_csv("results/cc_calibration.csv", index=False)
    d[["id", "lang", "year", "domain_hash", "topic", "score"]].to_csv("results/cc_scores.csv", index=False)


def intervals(group, stats, rng, n_boot):
    q = group.pred.mean()
    f, t, fb, tb = stats
    num = len(group)
    point = np.clip((q - f) / (t - f), 0, 1)
    q_boot = rng.binomial(num, (group.pred.sum() + 0.5) / (num + 1), n_boot) / num
    valid = tb > fb
    samples = np.clip((q_boot[valid] - fb[valid]) / (tb[valid] - fb[valid]), 0, 1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return [num, q, point, min(lo, point), max(hi, point)]


def sensitivity(d, pairs):
    rows = []
    for lang in ("en", "ru"):
        part = pairs[pairs.lang == lang]
        val = part[part.split == "val"]
        test = part[part.split == "test"]
        f, _, th = roc_curve(val.label, val.score, drop_intermediate=False)
        for limit in [0, 0.02, 0.05, 0.10]:
            cut = th[f <= limit][-1]
            fpr, tpr = test.assign(hit=test.score >= cut).groupby("label").hit.mean()
            for year, group in d[d.lang == lang].groupby("year"):
                q = (group.score >= cut).mean()
                share = np.clip((q - fpr) / (tpr - fpr), 0, 1)
                rows.append(dict(lang=lang, year=year, val_fpr_limit=limit, threshold=cut,
                                 test_fpr=fpr, test_tpr=tpr, raw_share=q, corrected_share=share))
    pd.DataFrame(rows).to_csv("results/cc_thresholds.csv", index=False)


def table():
    d = pd.read_csv("results/cc_scores.csv")
    pairs = pd.read_csv("results/cc_calibration.csv")
    sensitivity(d, pairs)
    rng = np.random.default_rng(710)
    n_boot = 5000
    stats, rates = {}, []
    for lang in ["en", "ru"]:
        z = pairs[pairs.lang == lang].copy()
        v = z[z.split == "val"]
        f, t, th = roc_curve(v.label, v.score)
        cut = th[np.argmax(t - f)]
        z["pred"] = (z.score >= cut).astype(int)
        a = z[z.split == "test"].pivot(index="group_id", columns="label", values="pred").to_numpy()
        fpr, tpr = a.mean(0)
        if tpr <= fpr:
            raise ValueError(lang)
        fb, tb = a[rng.integers(len(a), size=(n_boot, len(a)))].mean(axis=1).T
        stats[lang] = fpr, tpr, fb, tb
        d.loc[d.lang == lang, "pred"] = d.loc[d.lang == lang, "score"].ge(cut).astype(int)
        rates.append(dict(lang=lang, threshold=cut, n_pairs=len(a), fpr=fpr, tpr=tpr, valid=(tb > fb).mean()))
    pd.DataFrame(rates).to_csv("results/cc_rates.csv", index=False)
    top = set(d.topic.value_counts().head(10).index)
    columns = ["year", "lang", "domain", "n_docs", "raw_share", "corrected_share", "ci_low", "ci_high"]
    rows = []
    for (year, lang), g in d.groupby(["year", "lang"]):
        rows.append([year, lang, "all"] + intervals(g, stats[lang], rng, n_boot))
        for topic, h in g[g.topic.isin(top)].groupby("topic"):
            rows.append([year, lang, "topic/" + topic] + intervals(h, stats[lang], rng, n_boot))
    result = pd.DataFrame(rows, columns=columns)
    result.to_csv("cc_share.csv", index=False)
    print(pd.DataFrame(rates))
    print(result[result.domain == "all"].round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["encode", "build", "fit", "table"])
    args = p.parse_args()
    {"encode": encode, "build": build_matrix, "fit": fit, "table": table}[args.step]()
