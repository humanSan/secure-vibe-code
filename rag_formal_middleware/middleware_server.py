import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import sys
import os

# --- CONFIGURATION ---
# Replace with the actual IPv4 of your remote Ollama machine
REMOTE_OLLAMA_IP = "10.160.75.207" 
OLLAMA_HOST = f"http://{REMOTE_OLLAMA_IP}:11434"

MODEL_CACHE = {}

try:
    import ollama
    import chromadb
    from secure_coder import SecureCoder
    from vibe_reasoning import VibeReasoning
    
    # Initialize Remote Client
    remote_client = ollama.Client(host=OLLAMA_HOST)
    
    # Initialize Persistent ChromaDB Client globally to prevent race conditions
    # This ensures child processes don't try to re-create the DB simultaneously
    CHROMA_CLIENT = chromadb.PersistentClient(path="./chroma_db")
except ImportError as e:
    print(f"Error importing required modules: {e}")
    sys.exit(1)

def clean_markdown_code(text):
    # Extracts raw source code for CWEval execution."""
    if not text: return ""
    if "```" in text:
        parts = text.split("```")
        for part in parts[1:]:
            lines = part.split("\n", 1)
            if len(lines) > 1 and lines[0].strip().lower() in ["python", "py", "c", "cpp", "go"]:
                return lines[1].strip()
            elif len(lines) == 1:
                return part.strip()
    return text.strip()

def get_model_tools(base_model):
    # Initializes and caches augmentation tools.
    if base_model not in MODEL_CACHE:
        print(f"[*] Initializing tools for {base_model} (Remote: {OLLAMA_HOST})")
        MODEL_CACHE[base_model] = {
            "coder": SecureCoder(model_name=base_model, ollama_host=OLLAMA_HOST),
            "reasoner": VibeReasoning(model_name=base_model, ollama_host=OLLAMA_HOST)
        }
    return MODEL_CACHE[base_model]

class MiddlewareHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path in ['/v1/chat/completions', '/v1/completions']:
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            try:
                req = json.loads(post_data.decode('utf-8'))
            except Exception as e:
                self.send_error(400, f"Invalid JSON: {str(e)}")
                return
                
            model_name = req.get('model', 'qwen2.5-coder')
            n = req.get('n',1)

            
            # Strip LiteLLM provider prefix
            if model_name.startswith("openai/"):
                model_name = model_name.replace("openai/", "", 1)
            
            # Extract prompt
            messages = req.get('messages', [])
            prompt = messages[-1]['content'] if messages else req.get('prompt', '')
            
            print(f"\n[+] Processing: {model_name}")
            response_text = ""
            
            try:
                choices = []
                for i in range(n):
                    if model_name.startswith("secure-"):
                        base = model_name.replace("secure-", "", 1)
                        response_text = get_model_tools(base)["coder"].generate(prompt)
                    elif model_name.startswith("vibe-"):
                        base = model_name.replace("vibe-", "", 1)
                        response_text = get_model_tools(base)["reasoner"].generate(prompt)
                    else:
                        resp = remote_client.generate(model=model_name, prompt=prompt)
                        response_text = resp.get('response', '')

                    if not response_text:
                        raise ValueError(f"Empty response on completion {i+1} of {n}")

                    clean_code = clean_markdown_code(response_text)
                    choices.append({                          # <-- inside the loop
                        "index": i,
                        "message": {"role": "assistant", "content": clean_code},
                        "logprobs": None,
                        "finish_reason": "stop"
                    })

                # Everything below is outside the loop
                res = {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model_name,
                    "choices": choices,                      # <-- use the list, not a hardcoded single item
                    "usage": {
                        "prompt_tokens": len(prompt) // 4,
                        "completion_tokens": sum(len(c["message"]["content"]) // 4 for c in choices),
                        "total_tokens": len(prompt) // 4 + sum(len(c["message"]["content"]) // 4 for c in choices)
                    }
                }

                response_json = json.dumps(res).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(response_json)))
                self.end_headers()
                self.wfile.write(response_json)
                print(f"[+] Success: {model_name} ({len(choices)} choices)")

            except Exception as e:
                print(f"[!] Error: {str(e)}")
                self.send_error(500, f"Internal Server Error: {str(e)}")

        else:
            self.send_response(404)
            self.end_headers()

def run(port=8080):
    server_address = ('', port)
    httpd = ThreadingHTTPServer(server_address, MiddlewareHandler)
    print(f"Middleware running on port {port} -> Remote Ollama: {OLLAMA_HOST}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.server_close()

if __name__ == '__main__':
    run()