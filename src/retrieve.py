"""Arama (embedding) + isteğe bağlı reranker + recall@k ölçümü. LLM çağrısı YOK (Faz 2-3).

Kullanım:
  python src/retrieve.py 128 256 512             # sadece embedding araması
  python src/retrieve.py 128 256 512 --rerank    # ayrıca reranker
Çıktılar: cache/retr_<boyut>_<dense|rerank>.json ve results/retrieval_recall.csv
"""
import argparse

import numpy as np
import pandas as pd

from common import (CACHE, DATA, RESULTS, answer_spans, build_articles, chunk_has_answer,
                    load_config, load_json, save_json)

KS = [1, 3, 5, 10, 20]


def dense_search(q_emb, emb, n):
    try:
        import faiss
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        scores, ids = index.search(q_emb, n)
        return ids, scores
    except ImportError:
        sims = q_emb @ emb.T
        ids = np.argsort(-sims, axis=1)[:, :n]
        return ids, np.take_along_axis(sims, ids, axis=1)


def recall_rows(size, mode, ranked, questions, chunks, articles):
    rows = []
    for k in KS:
        hit = 0
        for q in questions:
            spans = answer_spans(q, articles)
            top = ranked[q["qid"]][:k]
            hit += any(chunks[r["chunk_id"]]["title"] == q["title"]
                       and chunk_has_answer(chunks[r["chunk_id"]], spans) for r in top)
        rows.append({"chunk_size": size, "mode": mode, "k": k, "recall": hit / len(questions)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes", nargs="+", type=int)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--top-n", type=int, default=20)
    args = ap.parse_args()

    cfg = load_config()
    questions = load_json(DATA / "questions.json")
    articles = build_articles(load_json(DATA / "paragraphs.json"))

    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer(cfg["embedding_model"])
    embedder.max_seq_length = 512
    q_emb = embedder.encode([cfg["embedding_query_prefix"] + q["question"] for q in questions],
                            batch_size=32, normalize_embeddings=True).astype("float32")

    reranker = None
    all_rows = []
    for size in args.sizes:
        chunks = load_json(CACHE / f"chunks_{size}.json")
        emb = np.load(CACHE / f"emb_{size}.npy")
        ids, scores = dense_search(q_emb, emb, args.top_n)

        dense = {q["qid"]: [{"chunk_id": int(i), "score": float(s)} for i, s in zip(ids[j], scores[j])]
                 for j, q in enumerate(questions)}
        save_json(dense, CACHE / f"retr_{size}_dense.json")
        all_rows += recall_rows(size, "dense", dense, questions, chunks, articles)
        print(f"[{size}] dense bitti")

        if args.rerank:
            if reranker is None:
                from sentence_transformers import CrossEncoder
                reranker = CrossEncoder(cfg["reranker_model"], max_length=512)
            pairs, owners = [], []
            for q in questions:
                for r in dense[q["qid"]]:
                    pairs.append((q["question"], chunks[r["chunk_id"]]["text"]))
                    owners.append(q["qid"])
            sc = reranker.predict(pairs, batch_size=16, show_progress_bar=True)
            by_q = {}
            for qid, s in zip(owners, sc):
                by_q.setdefault(qid, []).append(float(s))
            reranked = {}
            for q in questions:
                cands = dense[q["qid"]]
                order = np.argsort(-np.array(by_q[q["qid"]]))
                reranked[q["qid"]] = [{"chunk_id": cands[o]["chunk_id"], "score": by_q[q["qid"]][o]}
                                      for o in order]
            save_json(reranked, CACHE / f"retr_{size}_rerank.json")
            all_rows += recall_rows(size, "rerank", reranked, questions, chunks, articles)
            print(f"[{size}] rerank bitti")

    out = RESULTS / "retrieval_recall.csv"
    new = pd.DataFrame(all_rows)
    if out.exists():
        old = pd.read_csv(out)
        key = ["chunk_size", "mode", "k"]
        old = old.merge(new[key], on=key, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(["chunk_size", "mode", "k"]).to_csv(out, index=False)
    print(new.pivot_table(index=["chunk_size", "mode"], columns="k", values="recall").round(3))


if __name__ == "__main__":
    main()
