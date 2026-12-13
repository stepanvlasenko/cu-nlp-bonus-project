import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
from catboost import CatBoostClassifier

from features import features
from formatting import signal, adjust


def load_input(path):
    ids, texts, ends = [], [], []
    with open(path, encoding="utf-8-sig") as src:
        for i, line in enumerate(src, 1):
            item = json.loads(line)
            if not isinstance(item["id"], str) or not isinstance(item["text"], str):
                raise ValueError(i)
            ids.append(item["id"])
            ends.append(item["text"][-1:])
            t = item["text"].strip()
            texts.append(t if len(t) <= 24000 else t[:20000] + t[-4000:])
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate id")
    return ids, texts, signal(ends)


def scores(texts, config):
    if not texts:
        return np.zeros(0)
    import torch

    torch.manual_seed(710)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    from pool import classify

    weights = config["weights"]
    model = CatBoostClassifier().load_model("weights/style.cbm")
    s = weights["style"] * model.predict(features(texts), prediction_type="RawFormulaVal", thread_count=4)
    for name in ("q3", "eight"):
        s += weights[name] * classify(texts, name)
        torch.cuda.empty_cache()
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--clean-output")
    args = parser.parse_args()
    start = time.monotonic()
    config = json.loads(Path("weights/config.json").read_text(encoding="utf-8"))
    ids, texts, ends = load_input(args.input)
    s = scores(texts, config)
    if not np.isfinite(s).all():
        raise ValueError("Non-finite score")
    if args.clean_output:
        write_predictions(args.clean_output, ids, s, config)
    if not args.clean:
        s, weight = adjust(s, ends, config["format_likelihood"])
        print("format_weight", round(weight, 4))
    write_predictions(args.output, ids, s, config)
    print(len(ids), round(time.monotonic() - start, 2), "s")


def write_predictions(path, ids, s, config):
    with open(path, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["id", "score", "pred"])
        writer.writerows((i, f"{v:.9f}", int(v >= config["threshold"])) for i, v in zip(ids, s))


if __name__ == "__main__":
    main()
