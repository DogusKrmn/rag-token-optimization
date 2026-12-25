"""Ortak yardımcılar: yollar, config, veri, metrikler, chunking."""
import json
import re
import string
from collections import Counter, OrderedDict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
for _d in (DATA, CACHE, RESULTS, RESULTS / "details", CACHE / "answers"):
    _d.mkdir(parents=True, exist_ok=True)


# ---------- config / dosya ----------
def load_config():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_experiments():
    with open(ROOT / "experiments.yaml", encoding="utf-8") as f:
        return {e["id"]: e for e in yaml.safe_load(f)["experiments"]}


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


# ---------- metrikler (SQuAD standardı) ----------
_PUNCT = set(string.punctuation)


def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(pred, gold):
    p = normalize_answer(pred).split()
    g = normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    same = sum((Counter(p) & Counter(g)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def em_score(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def contains_score(pred, gold):
    g = normalize_answer(gold)
    return float(bool(g) and g in normalize_answer(pred))


def best(fn, pred, golds):
    return max(fn(pred, g) for g in golds)


# ---------- maliyet ----------
def cost_per_1000(in_tokens, out_tokens, cfg):
    return 1000 * (in_tokens * cfg["price_input_per_1m"] + out_tokens * cfg["price_output_per_1m"]) / 1e6


# ---------- doküman / chunking ----------
def build_articles(paragraphs, sep="\n\n"):
    """Aynı makalenin paragraflarını tek metinde birleştirir.
    para_start: her paragrafın makale metnindeki başlangıç karakteri."""
    arts = OrderedDict()
    for p in paragraphs:
        a = arts.setdefault(p["title"], {"text": "", "para_start": {}})
        if a["text"]:
            a["text"] += sep
        a["para_start"][p["para_id"]] = len(a["text"])
        a["text"] += p["text"]
    return arts


def chunk_spans(text, tokenizer, size):
    """Metni `size` token'lık pencerelere böler. (başlangıç_kar, bitiş_kar, token_sayısı) döner."""
    offs = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    spans = []
    for i in range(0, len(offs), size):
        w = offs[i:i + size]
        spans.append((w[0][0], w[-1][1], len(w)))
    return spans


def answer_spans(q, articles):
    """Sorunun doğru cevabının makale metnindeki karakter aralıkları."""
    base = articles[q["title"]]["para_start"][q["gold_para_id"]]
    return [(base + s, base + s + len(t)) for t, s in zip(q["answers"], q["answer_start"])]


def chunk_has_answer(chunk, spans):
    return any(chunk["start"] <= s and e <= chunk["end"] for s, e in spans)


# ---------- token sayacı ----------
def get_token_counter(cfg):
    """Tüm deneylerde AYNI tokenizer ile sayım. Yüklenemezse None döner."""
    name = cfg.get("count_tokenizer", "Qwen/Qwen3-8B")
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name)
        tok.model_max_length = 10 ** 8
        return lambda text: len(tok(text, add_special_tokens=False)["input_ids"])
    except Exception as e:  # noqa
        print(f"UYARI: sayım tokenizer'ı ({name}) yüklenemedi: {e}")
        return None
