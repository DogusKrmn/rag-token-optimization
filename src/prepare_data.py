import json
import random
from pathlib import Path
from datasets import load_dataset

SEED = 42
N_QUESTIONS = 500
OUT = Path("data")
OUT.mkdir(exist_ok=True)

ds = load_dataset("rajpurkar/squad", split="validation")

# 1) Doküman havuzu: benzersiz paragraflar
para_ids = {}
paragraphs = []
for ex in ds:
    key = (ex["title"], ex["context"])
    if key not in para_ids:
        para_ids[key] = len(paragraphs)
        paragraphs.append({
            "para_id": len(paragraphs),
            "title": ex["title"],
            "text": ex["context"],
        })

# 2) Sabit seed ile 500 soru seç
rng = random.Random(SEED)
chosen = sorted(rng.sample(range(len(ds)), N_QUESTIONS))

questions = []
for i in chosen:
    ex = ds[i]
    questions.append({
        "qid": ex["id"],
        "question": ex["question"],
        "answers": ex["answers"]["text"],
        "answer_start": ex["answers"]["answer_start"],
        "title": ex["title"],
        "gold_para_id": para_ids[(ex["title"], ex["context"])],
    })

# 3) Kaydet
with open(OUT / "paragraphs.json", "w", encoding="utf-8") as f:
    json.dump(paragraphs, f, ensure_ascii=False, indent=1)
with open(OUT / "questions.json", "w", encoding="utf-8") as f:
    json.dump(questions, f, ensure_ascii=False, indent=1)

# 4) Özet
words = [len(p["text"].split()) for p in paragraphs]
titles = {p["title"] for p in paragraphs}
gold = {q["gold_para_id"] for q in questions}
print("Paragraf sayısı:", len(paragraphs))
print("Makale sayısı:", len(titles))
print("Ortalama paragraf uzunluğu (kelime):", round(sum(words) / len(words)))
print("Soru sayısı:", len(questions))
print("Soruların geldiği benzersiz paragraf:", len(gold))