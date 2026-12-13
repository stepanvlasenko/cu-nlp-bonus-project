import math

import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file, save_file

from blocks import cache_path, stream
from protocol import data


MODELS = ("q3", "eight")
SEEDS = (710, 810, 910)


def sample(h, lengths, n):
    u = torch.linspace(0, 1, n, device=h.device)
    idx = (u[None, :] * (lengths[:, None] - 1)).round().long()
    x = h[torch.arange(len(h), device=h.device)[:, None], idx]
    return nn.functional.normalize(x.float(), dim=2).mul(math.sqrt(h.shape[-1])).bfloat16()


def read(d, path, n):
    with np.load(path) as a:
        assert np.array_equal(a["id"], d.id)
        lengths, width, order = a["lengths"], int(a["width"]), a["order"]
    x = np.memmap(path.with_suffix(".bin"), mode="c", dtype=np.int16, shape=(lengths.sum(), width))
    cache = torch.empty((len(d), n, width), device="cuda", dtype=torch.bfloat16)
    offsets = np.r_[0, lengths[order].cumsum()]
    for pos in range(0, len(d), 96):
        ids = order[pos:pos + 96]
        chunk = x[offsets[pos]:offsets[pos + len(ids)]]
        h = torch.from_numpy(chunk).view(torch.bfloat16).cuda()
        t = torch.as_tensor(lengths[ids], device="cuda")
        ix = (torch.linspace(0, 1, n, device="cuda")[None, :] * (t[:, None] - 1)).round().long()
        ix += (t.cumsum(0) - t)[:, None]
        z = nn.functional.normalize(h[ix].float(), dim=2)
        cache[ids] = z.mul(math.sqrt(width)).bfloat16()
    return cache


class Pool(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.project = nn.Sequential(nn.Dropout(0.1), nn.Linear(width, 128), nn.GELU())
        self.attn = nn.Linear(128, 1)
        self.head = nn.Sequential(nn.LayerNorm(128), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x):
        h = self.project(x)
        a = self.attn(h).float().softmax(1)
        return self.head((h.float() * a).sum(1)).flatten().float()


@torch.no_grad()
def predict(model, x, ids):
    model.eval()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        return torch.cat([model(x[ids[i:i+96]]) for i in range(0, len(ids), 96)]).cpu().numpy()


def train(x, y, tr, test, seed, epochs, export=False):
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    net = Pool(x.shape[-1]).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    target = torch.tensor(y, device="cuda", dtype=torch.float32)
    outs = []
    for epoch in range(epochs):
        rows = g.permutation(tr)
        net.train()
        for i in range(0, len(rows), 32):
            ids = rows[i:i+32]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = nn.functional.binary_cross_entropy_with_logits(net(x[ids]), target[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
        schedule.step()
        if export:
            if epoch >= 1:
                outs.append({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()})
        else:
            outs.append(predict(net, x, test))
    return outs if export else np.stack(outs)


def scores(x, y, tr, test, seed, epochs=5, count=3):
    outs = [train(x, y, tr, test, seed+100*j, epochs) for j in range(count)]
    return np.mean(outs, axis=0)


def load_cache(ds, name):
    return read(data(ds), cache_path(ds, name, 24, 1024), 256)


def fit_all(name):
    x = load_cache("public", name)
    y = data("public").label.to_numpy()
    models = []
    for seed in SEEDS:
        models.extend(train(x, y, np.arange(len(y)), None, seed, 5, export=True))
    weights = {f"{i}.{key}": v for i, state in enumerate(models) for key, v in state.items()}
    save_file(weights, f"weights/{name}.safetensors")


@torch.inference_mode()
def classify(texts, name):
    width = 2560 if name == "q3" else 4096
    heads = nn.ModuleList(Pool(width) for _ in range(12))
    heads.load_state_dict(load_file(f"weights/{name}.safetensors"))
    heads.eval().cuda()
    out = np.empty(len(texts), dtype=float)
    for ids, h, mask in stream(texts, name, 24, 1024):
        x = sample(h, mask.sum(1), 256)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            s = torch.stack([head(x) for head in heads]).mean(0)
        out[ids] = s.cpu().numpy()
    return out


if __name__ == "__main__":
    for model in MODELS:
        fit_all(model)
        torch.cuda.empty_cache()
        print(model, flush=True)
