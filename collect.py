import hashlib
import io
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from download import fetch

EN = "https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/9bb295ddab0e05d785b879661af7260fed5140fc/data"
RU = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/af9c13333eb981300149d5ca60a8e9d659b276b9/data/rus_Cyrl/test/000_00000.parquet"
DUMPS = ["2018-26", "2019-26", "2020-24", "2021-25", "2022-27", "2023-23", "2024-18"]
COLS = ["id", "url", "dump", "text", "language_score"]


def read_en(dump):
    import requests

    url = f"{EN}/CC-MAIN-{dump}/000_00000.parquet"
    with requests.get(url, headers={"Range": "bytes=0-3"}, stream=True, timeout=60) as r:
        r.raise_for_status()
        size = int(r.headers["Content-Range"].split("/")[-1])
    n = 8 + struct.unpack("<I", fetch(url, size - 8, size - 1)[:4])[0]
    footer = fetch(url, size - n, size - 1)
    meta = pq.read_metadata(io.BytesIO(b"PAR1" + footer))
    path = Path(f"work/{dump}.parquet")
    frames = []
    rng = np.random.default_rng(int(dump[:4]))
    groups = sorted(rng.choice(meta.num_row_groups, 4, replace=False))
    with path.open("wb") as f:
        f.write(b"PAR1")
        f.seek(size - n)
        f.write(footer)
        for i in groups:
            group = meta.row_group(int(i))
            cols = [group.column(j) for j in range(group.num_columns)]
            start = min(c.dictionary_page_offset or c.data_page_offset for c in cols)
            end = max((c.dictionary_page_offset or c.data_page_offset) + c.total_compressed_size for c in cols)
            f.seek(start)
            f.write(fetch(url, start, end - 1))
    with pq.ParquetFile(path) as reader:
        for i in groups:
            df = reader.read_row_group(int(i), columns=COLS).to_pandas()
            df["row_group"] = int(i)
            frames.append(df)
    path.unlink()
    return pd.concat(frames).assign(lang="en")


def read_ru():
    data = fetch(RU)
    df = pq.ParquetFile(io.BytesIO(data)).read(columns=COLS).to_pandas()
    df["row_group"] = np.arange(len(df)) // 1000
    return df.assign(lang="ru")


def domain(url):
    return urlsplit(url).netloc.lower().removeprefix("www.")


def normkey(s):
    return hashlib.sha256(re.sub(r"\W+", "", s.lower()).encode()).hexdigest()


def source(key):
    path = Path(f"work/{key}_source.parquet")
    if not path.exists():
        df = read_ru() if key == "ru" else read_en(key)
        df.to_parquet(path, index=False)
    return pd.read_parquet(path)


def main():
    Path("data").mkdir(exist_ok=True)
    Path("work").mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        d = pd.concat(pool.map(source, ["ru"] + DUMPS), ignore_index=True)
    d["domain"] = d.url.map(domain)
    d["year"] = d["dump"].str[8:12].astype(int)
    d["text"] = d.text.str.strip()
    d["length"] = d.text.str.len()
    d = d[d.year.between(2018, 2024) & d.length.between(350, 24000) & (d.language_score >= 0.8)].copy()
    d["digest"] = d.text.map(normkey)
    public = pd.read_parquet("public.parquet")
    d = d[~d.url.isin(public.url) & ~d.digest.isin(public.text.map(normkey))]
    d = d.sample(frac=1, random_state=710).drop_duplicates("url").drop_duplicates("digest")
    print(d.groupby(["lang", "year"]).size(), flush=True)
    target = d[(d.year < 2022) & d.length.between(550, 1500) & ~d.domain.isin(public.url.map(domain))]
    target = target[~target.text.str.contains(r"https?://|\S+@\S+|(?:\d[() +\-]*){10,}")]
    target = target.drop_duplicates("domain").groupby("lang").head(480).copy()
    assert target.groupby("lang").size().min() >= 360
    target.to_parquet("data/sources.parquet", index=False)
    d = d[~d.domain.isin(target.domain)]
    sample = d.groupby(["lang", "year"]).head(720).copy()
    print(sample.groupby(["lang", "year"]).size(), flush=True)
    assert sample.groupby(["lang", "year"]).ngroups == 14
    sample.to_parquet("work/crawls.parquet", index=False)
    manifest(sample)


def manifest(sample):
    meta = sample[["id", "year", "lang", "dump", "row_group", "length", "language_score", "digest"]].copy()
    for col in ["domain", "url"]:
        meta[col + "_hash"] = sample[col].map(lambda v: hashlib.sha256(v.encode()).hexdigest())
    meta.to_parquet("data/crawl_index.parquet", index=False)


if __name__ == "__main__":
    main()
