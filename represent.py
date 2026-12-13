from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.svm import SVC

from blocks import stream
from protocol import data, split, threshold, save


PROBES = {"base": (18, 896), "small": (18, 896), "q3": (24, 896), "mistral": (21, 1024)}


def means(d, name, layer, size):
    path = Path(f"work/public_{name}_{layer}_{size}_mean.npz")
    if not path.exists():
        out = None
        for ids, h, mask in stream(d.text.tolist(), name, layer, size):
            h = torch.nn.functional.normalize(h.float(), dim=2)
            z = (h * mask.unsqueeze(2)).sum(1) / mask.sum(1, keepdim=True)
            if out is None:
                out = np.empty((len(d), z.size(1)), dtype=np.float32)
            out[ids] = z.cpu().numpy()
        np.savez(path, x=out, id=d.id.to_numpy(dtype=str))
    with np.load(path) as a:
        assert np.array_equal(a["id"], d.id)
        return a["x"]


def benchmark(d, name):
    x = means(d, name, *PROBES[name])
    x /= np.maximum(1e-8, np.linalg.norm(x, axis=1, keepdims=True))
    kernel = x @ x.T
    y = d.label.to_numpy()
    scores, labels = np.zeros((2, len(d)))
    for k in range(5):
        tr, va, te = split(d, k)
        best = -1.
        for c in (5, 30, 100):
            model = SVC(C=c, kernel="precomputed").fit(kernel[np.ix_(tr, tr)], y[tr])
            val = model.decision_function(kernel[np.ix_(va, tr)])
            quality = average_precision_score(y[va], val)
            if quality > best:
                best = quality
                cut = threshold(y[va], val)
                scores[te] = model.decision_function(kernel[np.ix_(te, tr)])
                labels[te] = scores[te] >= cut
    save("public", "svm_" + name, d.id, scores, labels)


if __name__ == "__main__":
    d = data("public")
    for name in PROBES:
        benchmark(d, name)
