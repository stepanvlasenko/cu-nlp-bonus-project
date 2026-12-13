import argparse
import gc
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from protocol import data, save, split, threshold


class Detector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained("models/e5", local_files_only=True, attn_implementation="sdpa")
        self.encoder.embeddings.requires_grad_(False)
        for layer in self.encoder.encoder.layer[:3]:
            layer.requires_grad_(False)
        if self.encoder.pooler is not None:
            self.encoder.pooler.requires_grad_(False)
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(768, 1))

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        return self.head((hidden * mask).sum(1) / mask.sum(1)).flatten().float()


def encode(texts):
    tok = AutoTokenizer.from_pretrained("models/e5", local_files_only=True)
    input_ids = tok(["passage: " + s[:6000] for s in texts], max_length=512, padding=False, truncation=True)["input_ids"]
    return [torch.tensor(row) for row in input_ids]


def batch(tokens, ids):
    x = torch.nn.utils.rnn.pad_sequence([tokens[i] for i in ids], batch_first=True, padding_value=1).to("cuda")
    return x, (x != 1).long()


@torch.inference_mode()
def score(model, tokens, ids):
    model.eval()
    order = np.argsort([len(tokens[i]) for i in ids], kind="stable")
    s = np.empty(len(ids))
    for start in range(0, len(ids), 48):
        part = order[start:start + 48]
        s[part] = model(*batch(tokens, ids[part])).cpu().numpy()
    return s


def fit(tokens, y, tr, va, te, seed, epochs=3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Detector().cuda()
    optimizer = torch.optim.AdamW([{"params": net.encoder.parameters(), "lr": 2e-5},
                                    {"params": net.head.parameters(), "lr": 2e-4}], weight_decay=0.01)
    bs = 16
    steps = (len(tr) + bs - 1) // bs
    schedule = get_linear_schedule_with_warmup(optimizer, max(1, steps // 4), epochs * steps)
    labels = torch.tensor(y, dtype=torch.float32, device="cuda")
    best = -1
    started = time.monotonic()
    for epoch in range(epochs):
        net.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), bs):
            ids = order[i:i + bs]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = net(*batch(tokens, ids))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
            schedule.step()
        val = score(net, tokens, va)
        ap = average_precision_score(y[va], val)
        if ap > best:
            best = ap
            result = (val, score(net, tokens, te), epoch + 1)
        print(seed, epoch + 1, round(ap, 4), round(time.monotonic() - started, 1), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    args = parser.parse_args()
    d = data("public")
    y = d.label.to_numpy()
    tokens = encode(d.text)
    s, p = np.zeros((2, len(d)))
    for k in args.folds:
        path = Path(f"work/tuned_{k}.npz")
        tr, va, te = split(d, k)
        if not path.exists():
            a, b, e = fit(tokens, y, tr, va, te, 710 + k)
            np.savez(path, val=a, test=b, epoch=e, train_ids=d.id.iloc[tr].to_numpy(dtype=str))
            gc.collect()
            torch.cuda.empty_cache()
        with np.load(path) as a:
            assert np.array_equal(a["train_ids"], d.id.iloc[tr])
            s[te] = a["test"]
            p[te] = s[te] >= threshold(y[va], a["val"])
    if len(args.folds) == 5:
        save("public", "tuned", d.id, s, p)


if __name__ == "__main__":
    main()
