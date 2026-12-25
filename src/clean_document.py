"""Dosya ön temizleme: PDF/TXT oku, gürültüyü at (üst/alt bilgi, sayfa no, içindekiler,
telif satırı, tekrar eden paragraflar, isteğe bağlı kaynakça).

Kullanım:  python src/clean_document.py dosya.pdf [--drop-references]
Temiz metni data/cleaned_<ad>.txt olarak kaydeder ve kaç karakter/satır atıldığını yazar.
"""
import argparse
import re
from collections import Counter
from pathlib import Path

PAGE_NUM = re.compile(r"^\s*(page|sayfa|p\.)?\s*\d{1,4}(\s*(/|of|/)\s*\d{1,4})?\s*$", re.I)
TOC_LINE = re.compile(r".{3,}\.{4,}\s*\d{1,4}\s*$")
COPYRIGHT = re.compile(r"(©|\(c\)\s*\d{4}|copyright|all rights reserved|tüm hakları saklıdır)", re.I)
REF_HEADING = re.compile(r"^\s*(references|bibliography|kaynakça|kaynaklar)\s*$", re.I)


def read_pages(path):
    """Dosyayı sayfa listesi olarak okur (txt/md tek sayfa sayılır)."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return [(p.extract_text() or "") for p in PdfReader(str(path)).pages]
    return [path.read_text(encoding="utf-8-sig")]


def _shape(line):
    """Sayıları # ile değiştir: 'Rapor 2024 - 3' ile 'Rapor 2024 - 4' aynı şablon olsun."""
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip().lower()))


def _repeated_edge_lines(pages, edge=3):
    """Sayfaların ilk/son birkaç satırında sık tekrar eden şablonlar = üst/alt bilgi."""
    if len(pages) < 3:
        return set()
    counter = Counter()
    for p in pages:
        lines = [l for l in p.splitlines() if l.strip()]
        edge_lines = [l for l in lines[:edge] + lines[-edge:] if len(l.strip()) <= 100]  # üst/alt bilgi kısadır
        for l in set(map(_shape, edge_lines)):
            counter[l] += 1
    limit = max(3, int(0.5 * len(pages)))
    return {s for s, c in counter.items() if c >= limit and s}


def audited_pages(pages, clean=False, drop_references=False):
    """Keep raw numeric lines, formulas and page boundaries intact."""
    removed, result = [], []
    edges = Counter()
    for p in pages:
        rows = [s.strip() for s in p.splitlines() if s.strip()]
        edges.update(set(rows[:1] + rows[-1:]))
    refs = False
    for page, p in enumerate(pages, 1):
        rows = p.splitlines(keepends=True)
        ids = [i for i, s in enumerate(rows) if s.strip()]
        kept = []
        for i, row in enumerate(rows):
            s = row.strip()
            edge = i in ids[:1] + ids[-1:]
            if drop_references and REF_HEADING.fullmatch(s):
                refs = True
            if refs and re.fullmatch(r"(ekler|appendix|appendices|supplementary materials?)", s, re.I):
                refs = False
            reason = None
            if refs:
                reason = "Kaynakça"
            elif clean and edge and s:
                if re.fullmatch(r"(?:page|sayfa)\s+\d+(?:\s*(?:/|of)\s*\d+)?", s, re.I):
                    reason = "Sayfa numarası"
                elif len(s) < 100 and edges[s] >= max(3, len(pages)*0.7) and re.fullmatch(r"[^\W\d_][^\d=+%<>]*",s) and len(s.split()) >= 4:
                    reason = "Tekrarlanan kenar satırı"
            if reason:
                removed.append(dict(page=page, reason=reason, text=row.rstrip()))
            else:
                kept.append(row)
        result.append("".join(kept))
    return result, removed


def clean_pages(pages, drop_references=False):
    """Döner: (temiz_metin, istatistik_sözlüğü)"""
    before = sum(len(p) for p in pages)
    repeated = _repeated_edge_lines(pages)
    removed = Counter()

    kept_lines = []
    stop = False
    for p in pages:
        for line in p.splitlines():
            if stop:
                removed["kaynakça"] += 1
                continue
            s = line.strip()
            if not s:
                kept_lines.append("")
            elif drop_references and REF_HEADING.match(s):
                stop = True
                removed["kaynakça"] += 1
            elif PAGE_NUM.match(s):
                removed["sayfa_no"] += 1
            elif _shape(s) in repeated:
                removed["üst_alt_bilgi"] += 1
            elif TOC_LINE.match(s):
                removed["içindekiler"] += 1
            elif COPYRIGHT.search(s) and len(s) < 200:
                removed["telif"] += 1
            else:
                kept_lines.append(s)
        kept_lines.append("")

    text = "\n".join(kept_lines)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)        # satır sonu tireleme
    text = re.sub(r"[ \t]+", " ", text)
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]

    seen, unique = set(), []
    for b in blocks:                                      # tekrar eden paragrafları ele
        key = re.sub(r"\W+", " ", b.lower()).strip()
        if key in seen:
            removed["tekrar_paragraf"] += 1
            continue
        seen.add(key)
        unique.append(b)

    out = "\n\n".join(unique)
    stats = {"önce_karakter": before, "sonra_karakter": len(out),
             "azalma_yüzde": round(100 * (1 - len(out) / before), 1) if before else 0.0,
             "atılan": dict(removed)}
    return out, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--drop-references", action="store_true")
    a = ap.parse_args()
    from common import DATA
    text, st = clean_pages(read_pages(a.path), a.drop_references)
    out = DATA / f"cleaned_{Path(a.path).stem}.txt"
    out.write_text(text, encoding="utf-8")
    print(st)
    print("Kaydedildi:", out)

