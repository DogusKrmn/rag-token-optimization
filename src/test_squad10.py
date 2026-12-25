import time
import ollama
from datasets import load_dataset

MODEL = "qwen3:8b"

PROMPTS = {
    "short": (
        "Answer the question using only the given context. "
        "Reply with the shortest possible answer: a word, number, name or short phrase. "
        "Do not write full sentences. Do not explain. "
        "If the answer is not in the context, reply 'unknown'.\n\n"
        "Example:\n"
        "Question: Who wrote Hamlet?\n"
        "Answer: William Shakespeare"
    ),
    "verbose": (
        "Sadece verilen bağlama dayanarak soruyu cevapla. "
        "Cevabı mümkün olan en kısa biçimde ver, açıklama ekleme. "
        "Cevap bağlamda yoksa 'bilmiyorum' de."
    ),
}

PROMPT_NAME = "short"   # karşılaştırma için "verbose" yapıp tekrar çalıştırabilirsin
SYSTEM = PROMPTS[PROMPT_NAME]

ds = load_dataset("rajpurkar/squad", split="validation").shuffle(seed=42).select(range(10))

n_hit = 0
tot_in = tot_out = tot_time = 0
think_filled = 0

for i, ex in enumerate(ds):
    user = f"Context:\n{ex['context']}\n\nQuestion: {ex['question']}"
    t0 = time.time()
    r = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
        think=False,
        options={"temperature": 0, "num_ctx": 4096, "num_predict": 64},
    )
    dt = time.time() - t0
    pred = r.message.content.strip()
    gold = ex["answers"]["text"]
    hit = any(g.lower() in pred.lower() for g in gold)
    thinking = getattr(r.message, "thinking", None)

    n_hit += hit
    tot_in += r.prompt_eval_count
    tot_out += r.eval_count
    tot_time += dt
    think_filled += bool(thinking)

    print(f"--- {i+1} ---")
    print("Soru:", ex["question"])
    print("Doğru:", gold[0])
    print("Model:", pred)
    print(f"İçeriyor mu: {hit} | girdi: {r.prompt_eval_count} | çıktı: {r.eval_count} | {dt:.1f} sn")
    print("Thinking alanı:", "DOLU" if thinking else "BOŞ")

n = len(ds)
print("\n===== ÖZET =====")
print("Prompt:", PROMPT_NAME)
print(f"İçeriyor: {n_hit}/{n}")
print(f"Ort. girdi token: {tot_in/n:.0f}")
print(f"Ort. çıktı token: {tot_out/n:.1f}")
print(f"Ort. süre: {tot_time/n:.1f} sn")
print(f"Thinking dolu olan istek: {think_filled}/{n}")