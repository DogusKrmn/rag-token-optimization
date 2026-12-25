"""Qwen3 8B Studio için fonksiyonel RAG servis katmanı.

rag-token-opt projesindeki mevcut modülleri (clean_document, common, retrieve, generate)
doğrudan yeniden kullanarak PDF/TXT belgeler üzerinde belge temizleme, chunking,
embedding araması, isteğe bağlı reranking, GPU bellek yönetimi ve token tasarrufu
hesaplaması sağlar.
"""

from __future__ import annotations

import re
import gc
import threading
_LOCK = threading.Lock()
import hashlib
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np

# rag-token-opt/src yolunu göreli olarak ekle
_UI_DIR = Path(__file__).resolve().parent
_RAG_ROOT = _UI_DIR
_RAG_SRC = _RAG_ROOT / "src"
if str(_RAG_SRC) not in sys.path:
    sys.path.insert(0, str(_RAG_SRC))

from clean_document import audited_pages, read_pages  # noqa: E402
from common import chunk_spans, get_token_counter, load_config  # noqa: E402
from retrieve import dense_search  # noqa: E402

# Süreç içi önbellekler (tekil model ve doküman index önbelleği)
_CFG_CACHE: Optional[Dict[str, Any]] = None
_EMB_TOKENIZER = None
_EMB_MODEL = None
_RERANKER_MODEL = None
_TOKEN_COUNTER = None
_DOC_INDEX_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_MAX_DOC_CACHE = 4

DEFAULT_RAG_SYSTEM_PROMPT = (
    "Sen yalnızca verilen RAG Context (belge parçaları) içeriğine dayanarak soruları yanıtlayan bir belge analiz asistanısın. "
    "Aşağıdaki kurallara kesinlikle uy:\n"
    "1. Context içerisinde bulunmayan bilgileri kesinlikle ekleme.\n"
    "2. Başka araştırmalardan, genel bilgiden veya önceden öğrendiğin bilgilerden yararlanma.\n"
    "3. Bir bilgi Context içerisinde bulunmuyorsa başka yorum eklemeden şu cevabı ver: 'Bu bilgi verilen belge içeriğinde açıkça belirtilmemiştir.'\n"
    "4. İstatistiksel yöntemleri yalnızca belgede açıkça geçen yöntemlerden oluştur; benzer veya ilişkili yöntemleri kendiliğinden ekleme.\n"
    "5. Sayısal değerleri, işaretleri (-/+), ondalık basamakları, yüzdelik oranları ve uzun/kısa dönem ayrımını aynen koru.\n"
    "6. Araştırmanın bulgularını, sınırlılıklarını ve yazarların önerilerini birbirinden ayır; literatüre katkıyı araştırma sınırlılığı olarak gösterme.\n"
    "7. Birden fazla araştırma veya konuya ait bilgiler Context içerisinde bulunuyorsa bunları birbirine karıştırma.\n"
    "8. Kullanıcı birden fazla soru sorduğunda her soruyu ayrı ayrı ve sırasıyla cevapla.\n"
    "9. Belirsiz bilgileri tahmin ederek tamamlama."
)


def get_config() -> Dict[str, Any]:
    global _CFG_CACHE
    if _CFG_CACHE is None:
        _CFG_CACHE = load_config()
    return _CFG_CACHE


def get_rag_defaults() -> Dict[str, Any]:
    cfg = get_config()
    return {
        "clean": True,
        "drop_references": False,
        "rerank": True,
        "chunk_size": 256,
        "top_k": 8,
        "num_ctx": 8192,
        "llm_model": cfg.get("llm_model", "qwen3:8b"),
        "embedding_model": cfg.get("embedding_model", "intfloat/multilingual-e5-small"),
        "reranker_model": cfg.get("reranker_model", "BAAI/bge-reranker-v2-m3"),
        "count_tokenizer": cfg.get("count_tokenizer", "Qwen/Qwen3-8B"),
    }


def _get_embedder(cfg: Dict[str, Any]):
    """Embedding tokenizer ve modelini CPU üzerinde önbellekli olarak yükler.
    CPU üzerinde tutularak GPU VRAM'inin Reranker ve Ollama için boş kalması sağlanır.
    """
    global _EMB_TOKENIZER, _EMB_MODEL
    if _EMB_TOKENIZER is None or _EMB_MODEL is None:
        from sentence_transformers import SentenceTransformer
        from transformers import AutoTokenizer

        emb_name = cfg["embedding_model"]
        try:
            _EMB_TOKENIZER = AutoTokenizer.from_pretrained(emb_name, local_files_only=True)
            _EMB_MODEL = SentenceTransformer(emb_name, device="cpu", local_files_only=True)
        except Exception:
            _EMB_TOKENIZER = AutoTokenizer.from_pretrained(emb_name)
            _EMB_MODEL = SentenceTransformer(emb_name, device="cpu")
        _EMB_TOKENIZER.model_max_length = 10**8
        _EMB_MODEL.max_seq_length = 512
    return _EMB_TOKENIZER, _EMB_MODEL


def _get_counter(cfg: Dict[str, Any]):
    """Qwen/Qwen3-8B tokenizer tabanlı token sayacını önbellekli döndürür."""
    global _TOKEN_COUNTER
    if _TOKEN_COUNTER is None:
        _TOKEN_COUNTER = get_token_counter(cfg)
    return _TOKEN_COUNTER


def _get_reranker(cfg: Dict[str, Any]):
    """BAAI/bge-reranker-v2-m3 modelini tek sefer yükleyip bellekte önbellekli tutar.
    GPU'da yeterli boş VRAM varsa CUDA üzerinde, aksi halde CPU üzerinde tutar."""
    global _RERANKER_MODEL
    if _RERANKER_MODEL is None:
        from sentence_transformers import CrossEncoder
        import torch

        device = "cpu"
        print(f"[RAG] Reranker bir kez yükleniyor ({device}): {cfg['reranker_model']}")
        try:
            _RERANKER_MODEL = CrossEncoder(
                cfg["reranker_model"], max_length=512, device=device, local_files_only=True
            )
        except Exception:
            _RERANKER_MODEL = CrossEncoder(cfg["reranker_model"], max_length=512, device=device)
    return _RERANKER_MODEL


def _release_gpu_memory():
    """PyTorch CUDA önbelleğini temizler."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()



def prepare_document_index(path, pages, clean, drop_references, chunk_size, overlap):
    cfg = get_config()
    key = (_file_sha256(path), clean, drop_references, chunk_size, overlap)
    if key in _DOC_INDEX_CACHE:
        _DOC_INDEX_CACHE.move_to_end(key)
        return _DOC_INDEX_CACHE[key]
    pages, removed = audited_pages(pages, clean, drop_references)
    text = "\n\n".join(pages)
    tok, encoder = _get_embedder(cfg)
    offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    if not offsets:
        raise ValueError("Temizlemeden sonra metin kalmadı. Temizlemeyi kapatın.")
    spans, chunks = [], []
    i = 0
    while i < len(offsets):
        j = min(i + chunk_size, len(offsets))
        start = offsets[i][0] if i else 0
        end = offsets[j][0] if j < len(offsets) else len(text)
        spans.append((start, end))
        chunks.append(text[start:end])
        if j == len(offsets):
            break
        i = j - overlap
    boundaries, pos = [], 0
    for n, page in enumerate(pages, 1):
        boundaries.append((pos, pos + len(page), n))
        pos += len(page) + 2
    vectors = encoder.encode([cfg["embedding_passage_prefix"] + c for c in chunks],
                             normalize_embeddings=True, batch_size=16)
    entry = dict(text=text, chunks=chunks, spans=spans, removed=removed,
                 boundaries=boundaries, embeddings=np.asarray(vectors, dtype="float32"))
    _DOC_INDEX_CACHE[key] = entry
    if len(_DOC_INDEX_CACHE) > _MAX_DOC_CACHE:
        _DOC_INDEX_CACHE.popitem(last=False)
    return entry


def split_questions(question):
    lines = re.split(r"(?m)^\s*(?:\*\*)?\d{1,2}[.)]\s+", question)
    parts = [p.strip() for p in lines[1:] if p.strip()]
    if len(parts) < 2:
        parts = [p.strip() for p in question.split("?") if p.strip()]
    return parts if 2 <= len(parts) <= 30 else [question]


def retrieve_context(
    doc_index: Dict[str, Any],
    question: str,
    top_k: int = 5,
    rerank: bool = False,
):
    """retrieve.dense_search ile embedding araması yapar; istenirse reranker çalıştırıp GPU'dan boşaltır."""
    cfg = get_config()
    _, emb_model = _get_embedder(cfg)
    chunks = doc_index["chunks"]
    emb = doc_index["embeddings"]

    questions = split_questions(question)
    # A comparison can span two different passages. Search both periods.
    comparison = next((q for q in questions if re.search(r"kısa\s+ve\s+uzun\s+dönem", q, re.I)), None)
    if comparison:
        questions = [re.sub(r"kısa\s+ve\s+uzun\s+dönem", period, comparison, flags=re.I)
                     for period in ("kısa dönem", "uzun dönem")] + questions
    q_emb = emb_model.encode([cfg["embedding_query_prefix"] + q for q in questions], normalize_embeddings=True)
    q_emb = np.asarray(q_emb, dtype="float32")

    candidate_n = min(max(12 if rerank else 20, top_k), len(chunks))
    ids, scores = dense_search(q_emb, emb, min(len(chunks), max(20,candidate_n)) if comparison else candidate_n)
    order = [int(i) for i in ids[0] if i >= 0]
    score_map = {int(i): float(s) for i, s in zip(ids[0], scores[0]) if i >= 0}
    best_query, leaders = {}, []
    if len(questions) > 1:
        def terms(s):
            return {w[:6] for w in re.findall(r"\w+",s.lower()) if len(w)>=4 or w.isdigit()}
        vocab = [terms(c) for c in chunks]
        score_map = {}
        for q, row, sims in zip(questions, ids, scores):
            words = terms(q)
            weights = {w: np.log((len(chunks)+1)/(1+sum(w in v for v in vocab))) for w in words}
            labels = re.findall(r"(?:tablo|table|şekil)\s+\d+", q.lower())
            period = re.search(r"(kısa|uzun) dönem", q.lower())
            ranks = {}
            for idx, sim in zip(row, sims):
                cid = int(idx)
                match = sum(weights[w] for w in words & vocab[cid])/(sum(weights.values()) or 1)
                ranks[cid] = float(sim) + .18*match + .15*any(l in chunks[cid].lower() for l in labels)
                if period and period.group() + "de" in chunks[cid].lower() and re.search(r"\d[,.]\d+",chunks[cid]):
                    ranks[cid] += .16
                if ranks[cid] > score_map.get(cid, -2):
                    score_map[cid], best_query[cid] = ranks[cid], q
            leaders.append(max(ranks, key=ranks.get))
        order = list(dict.fromkeys(leaders + sorted(score_map,key=score_map.get,reverse=True)))[:candidate_n]
    print(f"[RAG] Dense ilk sıralama (ilk {min(5, len(order))}): {[(cid, round(score_map[cid], 4)) for cid in order[:5]]}")

    rerank_start = time.perf_counter()
    if rerank and order:
        reranker = _get_reranker(cfg)
        pairs = [(best_query.get(i, question), chunks[i]) for i in order]
        try:
            rr_scores = reranker.predict(pairs, batch_size=16)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                global _RERANKER_MODEL
                _RERANKER_MODEL = None
                _release_gpu_memory()
                from sentence_transformers import CrossEncoder
                _RERANKER_MODEL = CrossEncoder(
                    cfg["reranker_model"], max_length=512, device="cpu", local_files_only=True
                )
                rr_scores = _RERANKER_MODEL.predict(pairs, batch_size=16)
            else:
                raise
        ranked_indices = np.argsort(-np.asarray(rr_scores))
        order = [order[int(idx)] for idx in ranked_indices]
        score_map = {order[pos]: float(rr_scores[int(ranked_indices[pos])]) for pos in range(len(order))}
        print(f"[RAG] Reranker sonrası sıralama (ilk {min(5, len(order))}): {[(cid, round(score_map[cid], 4)) for cid in order[:5]]}")

    if leaders:
        order.sort(key=lambda cid: (bool(comparison) and cid not in leaders[:2], cid not in leaders))
    elapsed = time.perf_counter() - rerank_start if rerank else 0
    return order, score_map, elapsed


def merge_context(doc, ids):
    ranges = []
    for cid in sorted(ids):
        a, b = doc["spans"][cid]
        if ranges and a <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], b)
        else:
            ranges.append((a,b))
    return "\n\n".join(doc["text"][a:b] for a,b in ranges)


def stream_rag_answer(*args, **kwargs):
    with _LOCK:
        yield from _answer(*args, **kwargs)


def _answer(file_path, question, *, mode="rag", clean=True, drop_references=False,
            anchor=True, rerank=True, chunk_size=256, overlap=32, top_k=8, model=None,
            temperature=0, num_ctx=8192, think=False, system_prompt=None, output_limit=0):
    import ollama
    t_total_start = time.perf_counter()
    cfg = get_config()
    llm_model = model or cfg["llm_model"]
    if mode not in ("rag", "full") or llm_model != cfg["llm_model"]:
        raise ValueError("Belge modunda qwen3:8b ve Full Context veya Optimized RAG seçin.")
    if mode == "rag" and not (64 <= chunk_size <= 480 and 0 <= overlap <= chunk_size//2 and 1 <= top_k <= 20):
        raise ValueError("Parça 64–480, örtüşme 0 ile parça boyutunun yarısı, Top-K 1–20 olmalıdır.")
    use_num_ctx, use_temp, use_think = num_ctx, temperature, think
    if output_limit not in (0,512,1024,2048,4096):
        raise ValueError("Geçersiz yanıt sınırı.")
    multi = len(split_questions(question)) > 1
    reserve = min(output_limit or (4096 if think and multi else 2048 if multi or think else 1024), num_ctx//3)
    budget = num_ctx - reserve - 64
    path = Path(file_path)
    pages = read_pages(path)
    raw = "\n\n".join(pages)
    if not raw.strip():
        raise ValueError("Okunabilir metin yok. Taranmış PDF için OCR gerekiyor.")
    count = _get_counter(cfg)
    if not count:
        raise RuntimeError("Qwen tokenizer yüklenemedi.")
    system = system_prompt or DEFAULT_RAG_SYSTEM_PROMPT
    if not system_prompt:
        system += ("\nDoğrudan cevabı yaz. Giriş, başlık, soru metni ve tekrar kullanma. "
                   "Basit sorulara tek cümleyle yanıt ver. Ayrıntı veya tablo istendiğinde "
                   "istenen tüm verileri ve birimleri koru. Özetlerde kısa maddeler kullan. "
                   "Tablo yorumlarında önce yazarın tablonun yanında verdiği açıklamayı esas al. "
                   "Karşılaştırılan dönemleri ayrı sütunlarda göster.")
    if multi:
        system += "\nHer satırı '1. [doğrudan yanıt]' biçiminde numaralandır. Soruları kopyalama. Yöntem ve tablolar için çalışmanın kendi bulgularını kullan. Dayanak yoksa o maddeye 'Verilen metinde bulunamadı' yaz."
    def prompt(text):
        request = f"Context:\n{text}\n\nQuestion: {question}"
        if multi and not system_prompt:
            request += "\n\nYalnızca numaralı kısa cevapları ver. Soruları yazma. İstenen tabloyu ve tüm sayısal değerleri koru."
        return request
    def size(text):
        return count(system + "\n" + prompt(text))
    full = size(raw)
    exceeds = full > budget
    selected, removed = [], []
    total = 0
    retrieval = rr = indexing = 0
    if mode == "full":
        if exceeds:
            raise ValueError(f"Tam istem yaklaşık {full} token. Yanıt ve şablon payından sonra {budget} token kullanılabilir. Bağlamı artırın veya Optimized RAG seçin.")
        context = raw
    else:
        start = time.perf_counter()
        doc = prepare_document_index(path, pages, clean, drop_references, chunk_size, overlap)
        indexing = time.perf_counter() - start
        start = time.perf_counter()
        order, scores, rr = retrieve_context(doc, question, top_k, rerank)
        retrieval = time.perf_counter() - start - rr
        total, removed = len(doc["chunks"]), doc["removed"]
        # For research papers, keep the authors' own abstract ahead of cited studies.
        if anchor and top_k >= 2 and path.suffix.lower() == ".pdf":
            heading = re.search(r"(?im)^[ \t]*(öz|özet|abstract)[ \t]*\r?$", doc["text"][:4000])
            if heading:
                at = heading.end()
                cid = next((i for i,(x,y) in enumerate(doc["spans"]) if x <= at < y), None)
                if cid is not None:
                    order = [cid] + [i for i in order if i != cid]
                    scores[cid] = None
        ids = []
        for cid in order:
            trial = merge_context(doc, ids + [cid])
            if size(trial) > budget:
                continue
            ids.append(cid)
            context = trial
            a,b = doc["spans"][cid]
            source = [n for x,y,n in doc["boundaries"] if x < b and y > a] if path.suffix.lower()==".pdf" else []
            selected.append(dict(chunk_id=cid, pages=source, score=round(scores[cid],4) if scores[cid] is not None else None, text=doc["chunks"][cid]))
            if len(ids) >= top_k:
                break
        if not ids:
            raise ValueError("Bağlama parça sığmadı. Parça boyutunu küçültün veya bağlamı artırın.")
    user = prompt(context)
    prompts = {"system": system}
    rag = size(context) if mode == "rag" else None
    token_metrics = dict(mode=mode, output_limit=reserve, document_tokens=count(raw), full_prompt_tokens=full,
        rerank_candidates=len(order) if mode == "rag" and rerank else 0,
        rag_prompt_tokens=rag, tokenizer_name=cfg["count_tokenizer"], exceeds_num_ctx=exceeds,
        savings_pct=round(100*(1-rag/full),1) if rag and not exceeds else None,
        retrieval_sec=round(retrieval,3), rerank_sec=round(rr,3), index_sec=round(indexing,3))
    yield {"type":"rag_meta","meta":dict(token_metrics=token_metrics, total_chunks=total,
        selected_chunks=len(selected), sources=selected, removed=removed)}
    # 4. Ollama LLM çağrısı (generate.py ile aynı chat yapısı, streaming)
    t_llm_start = time.perf_counter()
    stream = ollama.chat(
        model=llm_model,
        messages=[
            {"role": "system", "content": prompts["system"]},
            {"role": "user", "content": user},
        ],
        stream=True,
        think=use_think,
        keep_alive="30m",
        options={
            "temperature": use_temp,
            "num_ctx": use_num_ctx,
            "num_predict": reserve,
        },
    )

    last_chunk = None
    for part in stream:
        last_chunk = part
        msg = getattr(part, "message", None)
        thinking_delta = getattr(msg, "thinking", None) or ""
        content_delta = getattr(msg, "content", None) or ""
        if thinking_delta or content_delta:
            yield {
                "type": "delta",
                "thinking": thinking_delta,
                "content": content_delta,
            }

    llm_dt = time.perf_counter() - t_llm_start
    total_dt = time.perf_counter() - t_total_start

    prompt_eval_count = getattr(last_chunk, "prompt_eval_count", None)
    eval_count = getattr(last_chunk, "eval_count", None)
    eval_ns = getattr(last_chunk, "eval_duration", None) or 0
    tok_per_sec = round(eval_count / (eval_ns / 1e9), 1) if (eval_count is not None and eval_ns) else None

    yield {
        "type": "done",
        "stats": {
            "truncated": getattr(last_chunk, "done_reason", "") == "length",
            "ollama_input_tokens": int(prompt_eval_count) if prompt_eval_count is not None else None,
            "ollama_output_tokens": int(eval_count) if eval_count is not None else None,
            "tok_per_sec": tok_per_sec,
            "llm_duration_sec": round(llm_dt, 2),
            "total_duration_sec": round(total_dt, 2),
            "token_metrics": token_metrics,
        },
    }


