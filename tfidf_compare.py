import argparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from baseline_tfidf import MAX_CHARS
from protocol import data, save, split, threshold


def benchmark(name):
    d = data(name)
    x = d.text.str[:MAX_CHARS]
    s = np.zeros(len(d))
    p = np.zeros(len(d))
    for k in (range(5) if name == "public" else [0]):
        tr, va, te = split(d, k)
        clf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=300000,
                                           sublinear_tf=True, min_df=3),
                            LogisticRegression(C=4, max_iter=2000, class_weight="balanced"))
        clf.fit(x.iloc[tr], d.label.iloc[tr])
        cut = threshold(d.label.iloc[va], clf.decision_function(x.iloc[va]))
        s[te] = clf.decision_function(x.iloc[te])
        p[te] = s[te] >= cut
        print(name, k, cut, flush=True)
    test = np.arange(len(d)) if name == "public" else te
    save(name, "tfidf", d.id.iloc[test], s[test], p[test])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    benchmark(parser.parse_args().dataset)
