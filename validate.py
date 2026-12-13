import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import torch

from predict import load_input


def run(cmd):
    print(" ".join(cmd), flush=True)
    subprocess.run([sys.executable] + cmd, check=True)


def check(src, dest, extra=None):
    cmd = ["predict.py", "--input", src, "--output", dest] + (extra or [])
    start = time.monotonic()
    run(cmd)
    duration = time.monotonic() - start
    ids, _, _ = load_input(src)
    pred = pd.read_csv(dest, dtype={"id": str}, keep_default_na=False)
    assert list(pred) == ["id", "score", "pred"] and list(pred.id) == ids and pred.id.is_unique
    assert np.isfinite(pred.score).all() and set(pred.pred) <= {0, 1}
    return pred, duration


def train():
    run(["pool.py"])


def checksums():
    files = sorted(Path("weights").glob("*"))
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.as_posix() for p in files
              if p.suffix in (".safetensors", ".cbm", ".json")]
    Path("weights/SHA256SUMS").write_text("\n".join(hashes) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if args.train:
        train()
        checksums()
    Path("results/final").mkdir(parents=True, exist_ok=True)
    Path("work").mkdir(exist_ok=True)
    d = pd.read_parquet("public.parquet", columns=["id", "text"])
    d.to_json("work/public.jsonl", lines=True, orient="records", force_ascii=False)
    d.sample(3000, random_state=710).to_json("work/bench.jsonl", lines=True, orient="records", force_ascii=False)
    tiny = ["", " ", "A", "界", "Ё\n", "a" * 650000, "Привет!\r\n", "おはよう", "⛄️", "\n" * 1000]
    pd.DataFrame({"id": [f"00{i}" for i in range(len(tiny))], "text": tiny}).to_json(
        "work/edge.jsonl", lines=True, orient="records", force_ascii=False)
    check("work/edge.jsonl", "work/edge.csv")
    check("sample_input.jsonl", "results/final/sample.csv")
    a, elapsed = check("work/bench.jsonl", "work/bench.csv")
    b, again = check("work/bench.jsonl", "work/repeat.csv")
    delta = abs(a.score - b.score).max()
    different = int((a.pred != b.pred).sum())
    identical = Path("work/bench.csv").read_bytes() == Path("work/repeat.csv").read_bytes()
    assert max(elapsed, again) < 1800 and different == 0 and delta <= 1e-3
    public, full = check("work/public.jsonl", "results/final/predictions.csv",
                         ["--clean-output", "results/final/clean.csv"])
    stats = dict(card=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                 gpu_count=torch.cuda.device_count(), n=3000, seconds=elapsed, repeat_seconds=again,
                 max_difference=delta, changed=different, identical=identical, public_n=len(public), public_seconds=full,
                 peak_process_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024)
    print(stats, flush=True)
    Path("results/final/benchmark.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
