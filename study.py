from pathlib import Path

import numpy as np
import torch

from pool import load_cache, scores, MODELS
from protocol import data, split, cache, holdouts


def experiment(name, x, y, tr, va, te, k):
    path = Path(f"work/{name}_triple_{k}.npz")
    if not path.exists():
        z = scores(x, y, tr, np.r_[va, te], 710 + k)
        np.savez(path, val=z[:, :len(va)], test=z[:, len(va):])
        print(name, k, flush=True)


def select_pairs(p):
    vec = cache("pairs", p, "e5")
    assert (p.label.to_numpy().reshape(-1, 2) == [0, 1]).all()
    assert np.array_equal(p.group_id.values[::2], p.group_id.values[1::2])
    similarity = (vec[::2] * vec[1::2]).sum(1)
    return np.flatnonzero((p.split == "train") & (np.repeat(similarity, 2) >= 0.90))


def study(name):
    d = data("public")
    y = d.label.to_numpy()
    x = load_cache("public", name)
    for k in range(5):
        experiment(name, x, y, *split(d, k), k)
    if name.endswith("_head"):
        return
    for gen, tr, te in holdouts(d):
        path = Path(f"work/{name}_triple_{gen}.npz")
        if not path.exists():
            np.savez(path, test=scores(x, y, tr, te, 710))
            print(name, gen, flush=True)
    p = data("pairs")
    a = load_cache("pairs", name)
    py = p.label.to_numpy()
    tr, va, te = split(p, 0)
    experiment(name + "_pairs", a, py, tr, va, te, 0)
    selected = select_pairs(p)
    train_x = torch.cat([x, a[selected]])
    train_y = np.r_[y, py[selected]]
    for k in range(5):
        t, v, test = split(d, k)
        experiment(name + "_more", train_x, train_y, np.r_[t, np.arange(len(d), len(train_y))], v, test, k)
    del train_x
    tr = np.flatnonzero(d.fold != 0)
    va = np.flatnonzero(d.fold == 0)
    blocks = [x, a[te], load_cache("perturb", name), load_cache("domain", name)]
    combined = torch.cat(blocks)
    ends = np.cumsum([len(va)] + [len(b) for b in blocks[1:]])
    z = scores(combined, y, tr, np.r_[va, np.arange(len(d), len(combined))], 710)
    v, orig, edited, domain = np.split(z[1:].mean(0), ends[:-1])
    np.savez(f"work/{name}_transfer.npz", val=v, original=orig, perturbed=edited, domain=domain)
    print(name, "transfer", flush=True)


if __name__ == "__main__":
    for model in (*MODELS, "q3_head"):
        study(model)
        torch.cuda.empty_cache()
