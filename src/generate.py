"""LLM ile cevap üret, metrikleri hesapla, kaydet (Faz 1-4).

Kullanım:
  python src/generate.py --list                       # deney id'lerini göster
  python src/generate.py full_context_short --limit 20   # hızlı deneme (20 soru)
  python src/generate.py rag_c512_k5_dense            # tek deney
  python src/generate.py --prefix rag_c256            # id'si bununla başlayan hepsi
Cevaplar cache/answers/<id>.jsonl dosyasına satır satır yazılır; yarıda kalırsa kaldığı yerden devam eder.
Detay tablosu: results/details/<id>.csv
"""
import argparse
import json
import time

import pandas as pd

from common import (CACHE, DATA, RESULTS, best, contains_score, em_score, f1_score,
                    get_token_counter, load_config, load_experiments, load_json)

_chunks, _retr = {}, {}


def build_context(exp, q, paragraphs_by_id):
    if exp["mode"] == "full_context":
        return paragraphs_by_id[q["gold_para_id"]]["text"]
    size = exp["chunk_size"]
    mode = "rerank" if exp.get("rerank") else "dense"
    if size not in _chunks:
        _chunks[size] = load_json(CACHE / f"chunks_{size}.json")
    if (size, mode) not in _retr:
        _retr[(size, mode)] = load_json(CACHE / f"retr_{size}_{mode}.json")
    top = _retr[(size, mode)][q["qid"]][: exp["top_k"]]
    return "\n\n".join(_chunks[size][r["chunk_id"]]["text"] for r in top)


def write_details(records, path):
    rows = []
    for r in records:
        rows.append({
            "qid": r["qid"], "pred": r["pred"], "gold": r["golds"][0],
            "EM": best(em_score, r["pred"], r["golds"]),
            "F1": best(f1_score, r["pred"], r["golds"]),
            "contains": best(contains_score, r["pred"], r["golds"]),
            "text_tokens": r["text_tokens"], "ollama_prompt_tokens": r["ollama_prompt_tokens"],
            "output_tokens": r["output_tokens"], "latency": r["latency"],
            "thinking_chars": r["thinking_chars"], "model": r["model"],
        })
    pd.DataFrame(rows).to_csv(path, index=False)


def run_experiment(exp, cfg, questions, paragraphs_by_id, count_tokens, limit):
    import ollama

    exp_id = exp["id"] + (f"__n{limit}" if limit else "")
    cache_file = CACHE / "answers" / f"{exp_id}.jsonl"
    done = {}
    if cache_file.exists():
        with open(cache_file, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                done[rec["qid"]] = rec

    qs = questions[:limit] if limit else questions
    system = cfg["prompts"][exp.get("prompt", cfg["active_prompt"])].strip()
    opts = {"temperature": cfg["temperature"], "num_ctx": cfg["num_ctx"],
            "num_predict": exp.get("num_predict", cfg["num_predict"])}
    if exp.get("stop"):
        opts["stop"] = exp["stop"]

    todo = [q for q in qs if q["qid"] not in done]
    print(f"\n=== {exp_id}: {len(qs)} soru, {len(done)} hazır, {len(todo)} çalışacak ===")
    with open(cache_file, "a", encoding="utf-8") as f:
        for n, q in enumerate(todo, 1):
            context = build_context(exp, q, paragraphs_by_id)
            user = f"Context:\n{context}\n\nQuestion: {q['question']}"
            t0 = time.time()
            r = ollama.chat(
                model=cfg["llm_model"],
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                think=cfg.get("think", False), options=opts, keep_alive="30m",
            )
            dt = time.time() - t0
            content = r.message.content or ""
            thinking = getattr(r.message, "thinking", None) or ""
            rec = {
                "qid": q["qid"], "pred": content.strip(), "golds": q["answers"],
                "text_tokens": count_tokens(system + "\n" + user) if count_tokens else None,
                "ollama_prompt_tokens": r.prompt_eval_count, "output_tokens": r.eval_count,
                "latency": dt, "model": r.model,
                "thinking_chars": len(thinking) + (len(content) if "<think>" in content else 0),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[q["qid"]] = rec
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  son: {rec['pred'][:50]!r}  ({dt:.1f} sn)")

    records = [done[q["qid"]] for q in qs]
    write_details(records, RESULTS / "details" / f"{exp_id}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--prefix")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    exps = load_experiments()
    if args.list:
        print("\n".join(exps))
        return
    chosen = list(args.ids) + [i for i in exps if args.prefix and i.startswith(args.prefix)]
    chosen = list(dict.fromkeys(chosen))
    if not chosen:
        raise SystemExit("Deney seçilmedi. Örnek: python src/generate.py full_context_short --limit 20")
    for i in chosen:
        if i not in exps:
            raise SystemExit(f"Bilinmeyen deney: {i}  (python src/generate.py --list)")

    cfg = load_config()
    questions = load_json(DATA / "questions.json")
    paragraphs_by_id = {p["para_id"]: p for p in load_json(DATA / "paragraphs.json")}
    count_tokens = get_token_counter(cfg)

    import ollama  # ısınma: modeli GPU'ya yükle (ölçüme dahil değil)
    ollama.chat(model=cfg["llm_model"], messages=[{"role": "user", "content": "hi"}],
                think=False, options={"num_predict": 1}, keep_alive="30m")

    for i in chosen:
        run_experiment(exps[i], cfg, questions, paragraphs_by_id, count_tokens, args.limit)


if __name__ == "__main__":
    main()
