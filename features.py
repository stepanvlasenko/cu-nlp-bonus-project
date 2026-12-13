import re
import zlib
from collections import Counter

import numpy as np


PATTERNS = [
    r"\n\n", r"\n{3,}", r" \n", r"  \n", r"   \n", r"\n +\n", r"\n  \* ", r"\n[-*] ",
    r"\n\n  \*", r"\n\n[-*]", r"\n *\d+[.)] ", r"\n\w", r"\n[#]+ ", r"(?m)^#{1,6}  ",
    r"(?m)^#{1,6} [^ ]", r"(?m)^ +\w", r"(?m)^.{1,24}$", r"(?m)^\s{0,2}[>#|]",
    r"\*\*", r"__", r"\*[^*\n]+\*", r"\[[^\]\n]{1,250}\]\(", r"\\[^\w\s]", r"\S +\|",
    r"https?://", r"www\.", r"\b\S+\.(?:ru|org|com)\b", r"&\w+;", r"<[^>\n]{0,250}>", r"---",
    r"\b\d+\b", r"\b(?:19|20)\d\d\b", r"\s{2,}", r"\S  \S", r"\b[A-ZА-ЯЁ]{2,}\b",
    r"[a-zа-яё][A-ZА-ЯЁ]", r"[.!?]\s+[A-ZА-ЯЁ]", r"[.!?]\n", r"[.!?]\n\n", r"[,;:] ",
    r"[\w][–—-][\w]", r" [–—-] ", r"[^\w\s]{3,}", r"\.\.\.", r" +[.,!?]", r"\w[.,]\w",
    r"(?i)\b(?:however|therefore|furthermore|moreover|accordingly|additionally|overall|ultimately)\b",
    r"(?i)\b(?:кроме того|также|таким образом|важно отметить|в целом|однако|является|это)\b",
    r"(?i)\b(?:rewrit\w+|rephras\w+|provided text|переписан\w+|исходн\w+ текст\w*)\b",
    r"[\u0400-\u04ff]", r"[a-zA-Z]", r"[^\x00-\x7Fа-яА-ЯёЁ]", r"[\t\u00a0\u200b\ufeff]"
]
REGEX = [re.compile(p) for p in PATTERNS]
CHARS = "\n #*_\\|:-—–()[]<>/.!?,;…«»“”‘’\"'&=+%@•~$"


def summary(items):
    a = np.asarray(list(items) or [0], dtype=float)
    return [a.mean(), a.std(), a.max(), np.median(a), np.mean(a <= 3), np.mean(a > 12)]


def style(text):
    t = text.strip()[:20000]
    n = max(1, len(t))
    chars = Counter(t)
    words = re.findall(r"\w+", t.casefold())
    nw = max(1, len(words))
    lines = [line.strip() for line in t.splitlines() if line.strip()]
    nl = max(1, len(lines))
    parts = [s for s in re.split(r"(?<=[.!?…])\s+|\n+", t) if s]
    counts = Counter(words)
    encoded = t.encode()
    x = [np.log1p(n), np.log1p(nw), np.log1p(nl), len(counts) / nw, len(set(lines)) / nl,
         max(counts.values(), default=0) / nw, len(zlib.compress(encoded, 1)) / max(1, len(encoded)),
         sum(i.isdigit() for i in t) / n, sum(i.isupper() for i in t) / n, sum(i.isalpha() for i in t) / n,
         len(chars) / n, sum(v == 1 for v in counts.values()) / nw, len(parts) / nw,
         sum(s.endswith((".", "!", "?")) for s in lines) / nl, len(lines[0]) if lines else 0,
         float(t.startswith("#")), float(t.startswith("**")), float(t.endswith((".", "?", "!"))),
         float(t.endswith(("**", "]", ">", ")", "|"))), t.count("\n\n") / max(t.count("\n"), 1)]
    x.extend(summary(map(len, words)))
    x.extend(summary(map(len, lines)))
    x.extend(summary(len(s.split()) for s in parts))
    x.extend(summary(map(len, re.split(r"\n\n+", t))))
    for k in (2, 3, 5):
        seq = list(zip(*(words[i:] for i in range(k))))
        x.append(len(set(seq)) / max(1, len(seq)))
    x.extend(chars[c] / n for c in CHARS)
    x.extend(len(pattern.findall(t)) / n for pattern in REGEX)
    return x


def nuisance(text):
    t = text.strip()
    n = max(1, len(t))
    return [np.log1p(n), len(re.findall(r"[а-яёА-ЯЁ]", t)) / n, len(re.findall(r"[A-Za-z]", t)) / n,
            t.count("\n") / n, t.count("#") / n, t.count("*") / n, t.count("|") / n,
            len(re.findall(r"(?m)^ *(?:\d+[.)]|[*-]) ", t)) / n]


def features(texts):
    return np.array([style(t) for t in texts], dtype=np.float32)


def combine(d):
    return np.hstack([d["style"], d["base"], d["small"], d["small"] - d["base"]])
