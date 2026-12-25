"""Chunk'la + embedding çıkar + diske kaydet (Faz 1-2).

Kullanım:  python src/build_index.py 128 256 512
Her chunk boyutu için cache/chunks_<boyut>.json ve cache/emb_<boyut>.npy üretir.
Zaten varsa atlar (yeniden hesaplamaz).
"""
import sys

import numpy as np

from common import CACHE, DATA, build_articles, chunk_spans, load_config, load_json, save_json


def main(sizes):
    cfg = load_config()
    articles = build_articles(load_json(DATA / "paragraphs.json"))

    from transformers import AutoTokenizer
    from sentence_transformers import SentenceTransformer

    tok = AutoTokenizer.from_pretrained(cfg["embedding_model"])
    tok.model_max_length = 10 ** 8
    model = None

    for size in sizes:
        cj, ce = CACHE / f"chunks_{size}.json", CACHE / f"emb_{size}.npy"
        if cj.exists() and ce.exists():
            print(f"[{size}] zaten var, atlandı")
            continue

        chunks = []
        for title, art in articles.items():
            for s, e, n in chunk_spans(art["text"], tok, size):
                chunks.append({"chunk_id": len(chunks), "title": title, "start": s, "end": e,
                               "n_tokens": n, "text": art["text"][s:e]})
        print(f"[{size}] {len(chunks)} chunk, ort. {np.mean([c['n_tokens'] for c in chunks]):.0f} token")

        if model is None:
            model = SentenceTransformer(cfg["embedding_model"])
            model.max_seq_length = 512
        texts = [cfg["embedding_passage_prefix"] + c["text"] for c in chunks]
        emb = model.encode(texts, batch_size=32, normalize_embeddings=True,
                           show_progress_bar=True).astype("float32")
        np.save(ce, emb)
        save_json(chunks, cj)
        print(f"[{size}] kaydedildi")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Kullanım: python src/build_index.py 128 256 512")
    main([int(x) for x in sys.argv[1:]])
