import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODELS = {
    "eight": ("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"),
    "e5": ("intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a"),
    "small": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "base": ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),
    "q25": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "q3": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
    "mistral": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71")
}


def fetch(url, start=None, end=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
    for i in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as r:
                if start is not None and (r.status != 206 or not r.headers["Content-Range"].startswith(f"bytes {start}-{end}/")):
                    raise ValueError(url)
                data = r.read()
                if start is not None and len(data) != end - start + 1:
                    raise ValueError(len(data))
                return data
        except Exception:
            if i == 4:
                raise
            time.sleep(2 ** i)


def download(name):
    repo, rev = MODELS[name]
    folder = Path("models") / name
    folder.mkdir(exist_ok=True, parents=True)
    meta = json.loads(fetch(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"))
    for entry in meta["siblings"]:
        key = entry["rfilename"]
        if "/" in key or not (key.endswith((".json", ".model", ".txt")) or (key.startswith("model") and key.endswith(".safetensors"))):
            continue
        path = folder / key
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{key}"
        size = entry["size"]
        if path.exists() and path.stat().st_size == size:
            continue
        temp = path.with_suffix(path.suffix + ".tmp")
        print(name, key, size, flush=True)
        chunk = 32 * 1024 ** 2

        def part(start):
            data = fetch(url, start, min(start + chunk, size) - 1)
            with temp.open("r+b") as f:
                f.seek(start)
                f.write(data)

        if size <= chunk:
            temp.write_bytes(fetch(url))
        else:
            with temp.open("wb") as f:
                f.truncate(size)
            with ThreadPoolExecutor(6) as pool:
                for i, _ in enumerate(pool.map(part, range(0, size, chunk))):
                    if i % 20 == 0:
                        print(name, i * 32, "MiB", flush=True)
        if "lfs" in entry:
            with temp.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != entry["lfs"]["sha256"]:
                    raise ValueError(key)
        elif hashlib.sha1(f"blob {size}\0".encode() + temp.read_bytes()).hexdigest() != entry["blobId"]:
            raise ValueError(key)
        temp.replace(path)
    print(name, "ready", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", choices=MODELS)
    for model in p.parse_args().models:
        download(model)
