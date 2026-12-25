import http.server
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import webbrowser
from email.parser import BytesParser
from email.policy import default as email_policy
from pathlib import Path

PORT = 5071
OLLAMA_URL = "http://127.0.0.1:11434"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def find_ollama_exe():
    in_path = shutil.which("ollama")
    if in_path:
        return in_path
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidate = os.path.join(local_app, "Programs", "Ollama", "ollama.exe")
    if os.path.isfile(candidate):
        return candidate
    return None


def is_ollama_running():
    try:
        with socket.create_connection(("127.0.0.1", 11434), timeout=0.6):
            return True
    except OSError:
        return False


def start_ollama_server():
    if is_ollama_running():
        return True, "Ollama zaten çalışıyor."

    exe = find_ollama_exe()
    if not exe:
        return False, "ollama.exe bulunamadı. Lütfen Ollama'nın kurulu olduğundan emin olun."

    kwargs = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        )

    try:
        subprocess.Popen([exe, "serve"], **kwargs)
    except Exception as exc:
        return False, f"Ollama başlatılamadı: {exc}"

    for _ in range(25):
        if is_ollama_running():
            return True, "Ollama sunucusu başlatıldı."
        time.sleep(0.25)

    return False, "Ollama başlatıldı ancak 11434 portu henüz yanıt vermedi."


class QwenUIHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=BASE_DIR, **kwargs)

    def log_message(self, format, *args):
        # Konsolu gereksiz statik dosya loglarıyla kirletme
        if args and str(args[0]).startswith(("POST /api/", "GET /local/")):
            super().log_message(format, *args)

    def parse_request(self):
        if not super().parse_request():
            return False
        hosts = {f"{h}:{self.server.server_port}" for h in ("localhost", "127.0.0.1")}
        if self.headers.get("Host") not in hosts or self.headers.get("Origin") not in {None, *("http://" + h for h in hosts)}:
            self.send_error(403)
            return False
        return True

    def send_json(self, status_code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        if self.path == "/local/status":
            self.send_json(200, {
                "ollama_running": is_ollama_running(),
                "ollama_found": find_ollama_exe() is not None,
                "ollama_url": OLLAMA_URL,
            })
            return

        if self.path == "/local/rag/defaults":
            try:
                import rag_service
                self.send_json(200, rag_service.get_rag_defaults())
            except Exception as exc:
                self.send_json(500, {"error": f"RAG yapılandırması okunamadı: {exc}"})
            return

        if (self.command, self.path) in (("GET","/api/tags"), ("POST","/api/chat")):
            self.handle_proxy("GET")
            return

        if self.path in ("/", ""):
            self.path = "/index.html"
        if self.path in ("/index.html","/tailwind.js","/marked.js","/highlight.js","/lucide.js","/theme.css"):
            super().do_GET()
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/local/start-ollama":
            ok, msg = start_ollama_server()
            self.send_json(200 if ok else 503, {"ok": ok, "message": msg})
            return

        if self.path == "/local/rag/ask":
            self.handle_rag_ask()
            return

        if (self.command, self.path) in (("GET","/api/tags"), ("POST","/api/chat")):
            self.handle_proxy("POST")
            return

        self.send_error(404, "Bulunamadı")

    def do_DELETE(self):
        if (self.command, self.path) in (("GET","/api/tags"), ("POST","/api/chat")):
            self.handle_proxy("DELETE")
            return
        self.send_error(404, "Bulunamadı")

    def handle_proxy(self, method):
        target = f"{OLLAMA_URL}{self.path}"
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length > 0 else None

        req = urllib.request.Request(
            target,
            data=body,
            headers={"Content-Type": "application/json"},
            method=method,
        )

        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in ("transfer-encoding", "content-length", "connection"):
                        self.send_header(k, v)
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                # NDJSON stream yanıtlarını satır bazında gecikmesiz ilet
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()

        except urllib.error.HTTPError as e:
            err_body = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(err_body)))
            self.end_headers()
            self.wfile.write(err_body)

        except urllib.error.URLError as e:
            self.send_json(503, {
                "error": "Ollama servisine ulaşılamadı. Üstteki 'Ollama'yı Başlat' butonunu kullanın veya Ollama uygulamasını açın.",
                "details": str(e.reason),
            })

        except (BrokenPipeError, ConnectionResetError):
            pass

    def parse_multipart(self):
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            raise ValueError("İstek multipart/form-data formatında olmalıdır.")
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length <= 0:
            raise ValueError("Boş istek gövdesi.")
        if content_length > 50 * 1024 * 1024:
            raise ValueError("Dosya boyutu 50 MB sınırını aşıyor.")

        body = self.rfile.read(content_length)
        raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
        msg = BytesParser(policy=email_policy).parsebytes(raw_msg)
        if not msg.is_multipart():
            raise ValueError("Multipart veri ayrıştırılamadı.")

        fields = {}
        files = {}
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if filename is not None:
                files[name] = (Path(filename).name, payload)
            else:
                fields[name] = payload.decode("utf-8", errors="replace")
        return fields, files

    def handle_rag_ask(self):
        try:
            import rag_service
        except Exception as exc:
            self.send_json(500, {"error": f"RAG modülü yüklenemedi: {exc}"})
            return

        streaming = False
        tmp_path = None
        try:
            fields, files = self.parse_multipart()
            if "file" not in files:
                self.send_json(400, {"error": "Lütfen bir PDF veya TXT dosyası yükleyin."})
                return

            filename, file_bytes = files["file"]
            ext = Path(filename).suffix.lower()
            if ext not in (".pdf", ".txt"):
                self.send_json(400, {"error": f"Desteklenmeyen dosya türü ({ext}). Yalnızca .pdf ve .txt desteklenir."})
                return
            if not file_bytes:
                self.send_json(400, {"error": "Yüklenen dosya boş."})
                return

            question = (fields.get("question") or "").strip()
            if not question:
                self.send_json(400, {"error": "Lütfen dosya hakkında bir soru yazın."})
                return

            def parse_bool(val, default):
                if val is None or val == "":
                    return default
                return str(val).strip().lower() in ("1", "true", "yes", "on", "evet")

            defaults = rag_service.get_rag_defaults()
            clean = parse_bool(fields.get("clean"), defaults["clean"])
            drop_references = parse_bool(fields.get("drop_references"), defaults["drop_references"])
            rerank = parse_bool(fields.get("rerank"), defaults["rerank"])
            chunk_size = max(64, min(2048, int(fields.get("chunk_size") or defaults["chunk_size"])))
            top_k = max(1, min(20, int(fields.get("top_k") or defaults["top_k"])))
            num_ctx = max(1024, min(32768, int(fields.get("num_ctx") or defaults["num_ctx"])))
            temperature = float(fields.get("temperature") if fields.get("temperature") not in (None, "") else 0.0)
            think = parse_bool(fields.get("think"), False)
            model = (fields.get("model") or defaults["llm_model"]).strip()
            system_prompt = (fields.get("system_prompt") or "").strip() or None

            print(
                f"[RAG] İstek alındı | dosya={filename} | clean={clean} | "
                f"drop_references={drop_references} | rerank={rerank} | "
                f"chunk_size={chunk_size} | top_k={top_k} | num_ctx={num_ctx}"
            )

            with tempfile.NamedTemporaryFile(delete=False, suffix=ext, prefix="qwen_rag_") as tf:
                tf.write(file_bytes)
                tmp_path = tf.name

            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            streaming = True
            for event in rag_service.stream_rag_answer(
                tmp_path,
                question,
                anchor=parse_bool(fields.get("anchor"), True),
                mode=fields.get("mode", "rag"),
                output_limit=int(fields.get("output_limit") or 0),
                overlap=int(fields.get("overlap", "32")),
                clean=clean,
                drop_references=drop_references,
                rerank=rerank,
                chunk_size=chunk_size,
                top_k=top_k,
                model=model,
                temperature=temperature,
                num_ctx=num_ctx,
                think=think,
                system_prompt=system_prompt,
            ):
                line = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()

        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            if not streaming:
                self.send_json(400, {"error": str(exc)})
                return
            try:
                err_line = (json.dumps({"type": "error", "error": str(exc)}, ensure_ascii=False) + "\n").encode("utf-8")
                self.wfile.write(err_line)
                self.wfile.flush()
            except Exception:
                self.send_json(500, {"error": str(exc)})
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass


def get_free_port(preferred):
    for p in range(preferred, preferred + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    return preferred


def main():
    no_browser = "--no-browser" in sys.argv
    auto_ollama = "--no-auto-ollama" not in sys.argv

    if auto_ollama and not is_ollama_running():
        print("[*] Ollama kapalı görünüyor, arka planda başlatılıyor...")
        ok, msg = start_ollama_server()
        print(f"[{'+' if ok else '!'}] {msg}")

    port = get_free_port(PORT)
    http.server.ThreadingHTTPServer.allow_reuse_address = True

    with http.server.ThreadingHTTPServer(("127.0.0.1", port), QwenUIHandler) as httpd:
        url = f"http://localhost:{port}"
        print("=" * 60)
        print("  Qwen3 8B Studio - Yerel Yapay Zeka Arayüzü")
        print("=" * 60)
        print(f"[+] Web Arayüzü : {url}")
        print(f"[+] Ollama Adres: {OLLAMA_URL}")
        print("=" * 60)
        print("Durdurmak için Ctrl + C tuşlarına basın.\n")

        if not no_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass

        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nSunucu kapatıldı.")


if __name__ == "__main__":
    main()


