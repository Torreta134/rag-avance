import json, urllib.request

import rutas  # noqa: F401  (fija la raíz del proyecto)

MODELS = ["llama3.2:1b", "gemma3:4b", "qwen2.5:3b"]
for m in MODELS:
    payload = {"model": m, "stream": False,
               "options": {"temperature": 0, "num_predict": 40, "seed": 42},
               "messages": [{"role": "user", "content": "Say hello in one short sentence."}]}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=300))
    print(m, "|", r["message"]["content"].strip())
    print("   carga: %.1f s | generación: %.1f s" % (r["load_duration"]/1e9, r["eval_duration"]/1e9))
