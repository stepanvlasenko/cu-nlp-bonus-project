import json
import re
from pathlib import Path

import pandas as pd
import requests

from collect import normkey
from download import fetch

SETS = {
    "forum": ("SetFit/20_newsgroups", "f1b91292074e7cfb69be58b642d583ec262f30ed"),
    "qa": ("allenai/sciq", "2c94ad3e1aafab77146f384e23536f97a4849815"),
    "science": ("ccdv/arxiv-classification", "d4bf86db1cecd1f42e5ef24f1718d7c02c3250a7")
}


def examples(kind):
    if kind == "code":
        for name in ["introduction", "controlflow", "datastructures", "modules", "inputoutput", "errors", "classes", "stdlib", "stdlib2"]:
            url = f"https://raw.githubusercontent.com/python/cpython/v3.9.0/Doc/tutorial/{name}.rst"
            text = fetch(url).decode()
            last = 0
            for m in re.finditer(r"\n +>>> ", text):
                if m.start() < last + 300:
                    continue
                start = text.rfind("\n\n", last, m.start() - 100)
                if start == -1:
                    start = last
                last = text.find("\n\n", m.start() + 160)
                if last < 0:
                    break
                yield url + "#" + str(start), text[start:last]
        return
    repo, rev = SETS[kind]
    for offset in range(0, 250, 50):
        query = {"dataset": repo, "config": "default", "split": "train", "offset": offset, "length": 50}
        url = requests.Request("GET", "https://datasets-server.huggingface.co/rows", params=query).prepare().url
        rows = json.loads(fetch(url))["rows"]
        for item in rows:
            r = item["row"]
            source = f"https://huggingface.co/datasets/{repo}/tree/{rev}#train-{item['row_idx']}"
            if kind == "qa":
                t = r["question"] + "\n" + r["correct_answer"] + ". " + r["support"]
            elif kind == "science":
                part = re.split(r"(?i)\babstract\b[. \n:—-]*", r["text"], maxsplit=1)
                if len(part) == 1:
                    continue
                t = re.split(r"(?i)\n\s*(?:[1I][. ]*)?(?:keywords|introduction|index terms)\b", part[1], maxsplit=1)[0]
                t = " ".join(t.split())[:1500].rsplit(". ", 1)[0]
            else:
                t = r["text"]
            yield source, t


def main():
    rows = []
    seen = set()
    for kind in [*SETS, "code"]:
        n = 0
        for url, text in examples(kind):
            text = text.strip()
            key = normkey(text)
            if not 240 <= len(text) <= 1650 or key in seen or re.search(r"\S+@\S+|(?:\d[() +\-]*){10,}", text):
                continue
            seen.add(key)
            rows.append(dict(id=key[:24], text=text, lang="en", url=url, split="test", dump=kind))
            n += 1
            if n == 40:
                break
        print(kind, n, flush=True)
    Path("data").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_parquet("data/domains_raw.parquet", index=False)


if __name__ == "__main__":
    main()
