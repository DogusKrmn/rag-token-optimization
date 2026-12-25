"""Terminal and Studio share the same PDF/TXT generation path."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag_service import stream_rag_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file_path")
    ap.add_argument("question")
    ap.add_argument("--mode", choices=["rag","full"], default="rag")
    for flag in ("clean","rerank","drop-references","anchor"):
        ap.add_argument("--"+flag, action=argparse.BooleanOptionalAction, default=flag!="drop-references")
    for flag,value in (("top-k",8),("chunk-size",256),("overlap",32),("num-ctx",8192)):
        ap.add_argument("--"+flag,type=int,default=value)
    for event in stream_rag_answer(**vars(ap.parse_args())):
        if event["type"]=="delta":
            print(event["content"],end="",flush=True)
        else:
            print(json.dumps(event,ensure_ascii=False),file=sys.stderr)
    print()


if __name__ == "__main__":
    main()
