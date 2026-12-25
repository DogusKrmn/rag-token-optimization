"""Run against the local Studio server. python benchmark.py [PDF directory] [port]"""
import json, sys, requests, yaml
from pathlib import Path
from src.common import best, em_score, f1_score
root = Path(__file__).resolve().parent
url = "http://127.0.0.1:" + (sys.argv[2] if len(sys.argv)>2 else "5071")
cfg = yaml.safe_load((root/"config.yaml").read_text(encoding="utf8"))
def run(name, data, q, **opts):
    args = dict(question=q,temperature=0,top_k=2,think="false",rerank="false",clean="false",num_ctx=4096)
    args.update(opts)
    res = requests.post(url+"/local/rag/ask",files={"file":(name,data)},data=args,timeout=600)
    res.raise_for_status()
    events = [json.loads(line) for line in res.content.splitlines() if line]
    if events[-1]["type"]!="done":
        print(json.dumps(dict(file=name,error=events[-1],question=q),ensure_ascii=False),flush=True)
        return
    meta = events[0]["meta"]
    answer = "".join(e.get("content","") for e in events)
    row = dict(top_k=2,file=name,question=q,answer=answer,**opts,**events[-1]["stats"])
    row.pop("system_prompt",None)
    if "system_prompt" in opts:
        row.update(EM=best(em_score,answer,item["answers"]),F1=best(f1_score,answer,item["answers"]),
                   answer_present=any(g.lower() in c["text"].lower() for c in meta["sources"] for g in item["answers"]) if opts["mode"]=="rag" else None)
    row["pages"]=[c["pages"] for c in meta["sources"]]
    print(json.dumps(row,ensure_ascii=False),flush=True)
questions, pars = [json.loads((root/"data"/(s+".json")).read_text(encoding="utf8")) for s in ("questions","paragraphs")]
sample = "\n\n".join(p["text"] for p in pars[:10]).encode()
for item in [q for q in questions if q["gold_para_id"]<10][:6]:
    for mode in ("full","rag"):
        run("sample.txt",sample,item["question"],mode=mode,system_prompt=cfg["prompts"]["short"])
if len(sys.argv)>1:
    for file,q in [("makale.pdf","Türkiye çalışması hangi dönemi kapsamaktadır ve hangi sınır testi kullanılmıştır?"),("makale2.pdf","Hangi yılın PISA verileri kullanılmış ve hangi yöntem en iyi performansı göstermiştir?")]:
        data=(Path(sys.argv[1])/file).read_bytes()
        run(file,data,q,mode="full",num_ctx=24576)
        run(file,data,q,mode="rag",num_ctx=24576)
        run(file,data,q,mode="rag",num_ctx=24576,clean="true")


