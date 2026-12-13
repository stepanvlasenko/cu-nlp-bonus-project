import argparse
import os
import subprocess
import sys
from pathlib import Path


def run(cmd):
    print(cmd, flush=True)
    subprocess.run([sys.executable] + cmd.split(), check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    for path in ["work", "data", "results", "weights"]:
        Path(path).mkdir(exist_ok=True)
    os.environ.update(OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
    run("prepare.py")
    if args.collect or args.generate:
        run("collect.py")
        run("domains.py")
    if args.generate:
        run("generate.py pairs")
        run("generate.py perturb")
        run("generate.py domain")
    for d in ["public", "pairs", "perturb", "domain"]:
        run(f"encoders.py {d}")
    for d in ["public", "pairs"]:
        run(f"tfidf_compare.py {d}")
        run(f"compare.py benchmark {d}")
    run("tune.py")
    run("represent.py")
    for model in ["q3", "eight"]:
        run(f"blocks.py --model {model} public pairs perturb domain")
    run("blocks.py --head public")
    run("study.py")
    run("train.py")
    run("compare.py logo")
    run("checks.py")
    run("mix.py")
    for d in ["public", "pairs"]:
        run(f"compare.py summary {d}")
    run("robustness.py")
    run("controls.py")
    for m in ["ensemble", "adaptive"]:
        run(f"evaluate.py --labels public.parquet --predictions results/public/{m}.csv --out results/{m}_official.json")
    if args.collect or args.generate or not Path("data/cc_features.npz").exists():
        run("cc.py encode")
        run("cc.py build")
    run("cc.py fit")
    run("cc.py table")
    run("charts.py")
    if args.validate:
        run("validate.py --train")
        for mode, name in [("predictions", "official"), ("clean", "training_clean")]:
            run(f"evaluate.py --labels public.parquet --predictions results/final/{mode}.csv --out results/final/{name}.json")


if __name__ == "__main__":
    main()
