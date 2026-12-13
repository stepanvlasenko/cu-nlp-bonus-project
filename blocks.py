import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from encoders import batches
from protocol import data


def chunks(tok, texts, size, head_only=False):
    ids = []
    for t in texts:
        head = tok.encode(t[:6000], add_special_tokens=False, truncation=True, max_length=size + 1)
        if len(head) > size and not head_only:
            tail = tok.encode(t[-4000:], add_special_tokens=False)
            head = head[:size * 2 // 3] + tail[-(size - size * 2 // 3):]
        ids.append(head[:size] or tok.encode(" ", add_special_tokens=False))
    return ids


def backbone(name, depth):
    path = "models/" + name
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    net = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
    net.layers = net.layers[:depth]
    net.norm = torch.nn.Identity()
    return tok, net.eval().cuda()


@torch.no_grad()
def stream(texts, name, layer, size, head_only=False):
    tok, net = backbone(name, layer)
    docs = chunks(tok, texts, size, head_only)
    for ids in batches(list(map(len, docs)), 16):
        seq = [torch.tensor(docs[j]) for j in ids]
        x = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True, padding_value=tok.pad_token_id).cuda()
        lengths = torch.tensor([len(t) for t in seq], device="cuda")
        mask = torch.arange(x.size(1), device="cuda")[None, :] < lengths[:, None]
        h = net(x, attention_mask=mask.long(), use_cache=False).last_hidden_state
        yield ids, h, mask


def collect(d, name, layer, size, path, head_only=False):
    start = time.monotonic()
    lengths = np.empty(len(d), dtype=int)
    order = []
    with path.with_suffix(".bin").open("wb") as f:
        for i, (ids, h, mask) in enumerate(stream(d.text.tolist(), name, layer, size, head_only)):
            lengths[ids] = mask.sum(1).cpu().numpy()
            order.extend(ids)
            h[mask].view(torch.int16).cpu().numpy().tofile(f)
            if i % 50 == 0:
                print(i * 16, round(time.monotonic() - start, 1), flush=True)
    np.savez(path, order=order, lengths=lengths, width=h.size(-1), id=d.id.to_numpy(dtype=str))
    print(len(d), lengths.sum(), round(time.monotonic() - start, 1), flush=True)


def cache_path(ds, name, layer, size):
    return Path(f"work/{ds}_{name}_{layer}_{size}.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("datasets", nargs="+")
    p.add_argument("--model", default="q3")
    p.add_argument("--layer", type=int, default=24)
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--head", action="store_true")
    a = p.parse_args()
    for ds in a.datasets:
        path = cache_path(ds, a.model + ("_head" if a.head else ""), a.layer, a.size)
        if not path.exists():
            collect(data(ds), a.model, a.layer, a.size, path, a.head)
