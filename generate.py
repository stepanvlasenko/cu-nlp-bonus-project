import argparse
import gc
import re
from pathlib import Path

import pandas as pd
import torch

from download import MODELS
from encoders import batches, load

NAMES = ["q25", "q3", "mistral"]
KINDS = ["rewrite", "title", "continue", "retell"]
TASKS = {
    "en": {
        "rewrite": "Rewrite this page, preserving its meaning, language and formatting.",
        "title": "Write an informative web page based on this heading or topic.",
        "continue": "Continue this passage in the same style, without repeating the beginning.",
        "retell": "Retell the following in your own words for a general audience.",
        "attack": "Paraphrase the passage. Vary sentence rhythm and word order, use natural language and keep all facts.",
        "edit": "Proofread this text. Only correct typos and grammar. Preserve the wording and formatting wherever possible.",
        "domain": "Rewrite this text in its original genre. Keep all technical details and code unchanged."
    },
    "ru": {
        "rewrite": "Перепиши эту страницу, сохраняя смысл, язык и оформление.",
        "title": "Напиши содержательную веб-страницу по этому заголовку или теме.",
        "continue": "Продолжи фрагмент в том же стиле. Не повторяй начало.",
        "retell": "Перескажи материал своими словами для широкой аудитории.",
        "attack": "Перефразируй фрагмент. Меняй ритм фраз и порядок слов, пиши естественно, сохрани все факты.",
        "edit": "Вычитай текст. Исправь только опечатки и грамматику. Максимально сохрани лексику и форматирование.",
        "domain": "Перепиши текст в исходном жанре. Сохрани все технические детали и код."
    }
}


def prompt(text, lang, kind):
    words = text.split()
    prefix = ""
    if kind == "title":
        text = " ".join(words[:14])
    if kind == "continue":
        prefix = " ".join(words[:max(6, len(words) // 5)]) + " "
        text = prefix.strip()
    n = len(words) - len(prefix.split())
    ending = (f"Write about {n} words in English. Return just the text, without a preface." if lang == "en"
              else f"Напиши примерно {n} слов по-русски. Верни только сам текст без предисловия.")
    return TASKS[lang][kind] + " " + ending + "\n\n" + text, prefix


@torch.inference_mode()
def generate(part, name):
    tok, model = load(name)
    tok.padding_side = "left"
    prompts, prefixes = zip(*(prompt(row.text, row.lang, row.kind) for row in part.itertuples()))
    chats = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False) for p in prompts]
    output = [""] * len(chats)
    for i, ids in enumerate(batches([len(s) for s in chats], 40)):
        batch = tok([chats[j] for j in ids], padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
        tokens = model.generate(**batch, do_sample=True, temperature=0.76, top_p=0.92, top_k=40,
                                max_new_tokens=512, pad_token_id=tok.pad_token_id)
        answers = tok.batch_decode(tokens[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
        for j, a in zip(ids, answers):
            output[j] = prefixes[j] + a.strip()
        print(name, i + 1, len(ids), flush=True)
    return list(prompts), output


def plan():
    rows = []
    for lang, group in pd.read_parquet("data/sources.parquet").groupby("lang"):
        frame = group.reset_index(drop=True)
        for i, item in frame.iterrows():
            k = i // 12
            row = item.to_dict()
            row.update(model=NAMES[i % 3], kind=KINDS[(i // 3) % 4],
                       split="train" if k < 28 else "val" if k < 34 else "test")
            rows.append(row)
    return pd.DataFrame(rows)


def pairs(d):
    records = []
    seen = set()
    for r in d.itertuples():
        a = r.text.strip()
        b = r.response.strip()
        ratio = len(b) / len(a)
        pattern = r"[а-яё]" if r.lang == "ru" else "[a-z]"
        ka, kb = [re.sub(r"\W+", "", t.lower()) for t in (a, b)]
        if (not 0.53 <= ratio <= 1.65 or ka == kb or ka in seen or kb in seen or
                len(re.findall(pattern, b.lower())) < len(b) * 0.38):
            continue
        seen.update([ka, kb])
        group = r.id.removeprefix("<urn:uuid:").removesuffix(">")
        for label, text in enumerate([a, b]):
            records.append(dict(id=group + f"-{label}", text=text, label=label, generator=MODELS[r.model][0] if label else "human",
                                source_id=r.id, group_id=group, lang=r.lang, length=len(text), kind=r.kind, url=r.url,
                                split=r.split, dump=r.dump, prompt=r.prompt if label else "", model=r.model))
    result = pd.DataFrame(records)
    return result


def perturb(d):
    d = d[d.split == "test"].copy()
    d["kind"] = d.label.map({0: "edit", 1: "attack"})
    d["original_id"] = d.id
    d["id"] = d.kind + "-" + d.id
    d["generator"] = MODELS["q3"][0]
    d["prompt"], d["text"] = generate(d, "q3")
    d["length"] = d.text.str.len()
    d.to_parquet("data/perturb.parquet", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["pairs", "perturb", "domain"])
    args = parser.parse_args()
    torch.manual_seed(710)
    if args.task == "perturb":
        perturb(pd.read_parquet("data/pairs.parquet"))
    elif args.task == "domain":
        d = pd.read_parquet("data/domains_raw.parquet")
        d["kind"] = "domain"
        d["model"] = "q3"
        d["prompt"], d["response"] = generate(d, "q3")
        result = pairs(d)
        result.to_parquet("data/domain.parquet", index=False)
    else:
        d = plan()
        parts = []
        for i, name in enumerate(NAMES):
            path = Path(f"work/generation_{name}.parquet")
            if not path.exists():
                torch.manual_seed(710 + i)
                part = d[d.model == name].copy()
                part["prompt"], part["response"] = generate(part, name)
                part.to_parquet(path, index=False)
                gc.collect()
                torch.cuda.empty_cache()
            parts.append(pd.read_parquet(path))
        result = pairs(pd.concat(parts))
        print(result.groupby(["model", "lang", "kind", "split"]).size().unstack())
        result.to_parquet("data/pairs.parquet", index=False)


if __name__ == "__main__":
    main()
