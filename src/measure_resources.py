"""Mide la RAM real de cada modelo en Ollama y actualiza el notebook y el informe.

Uso, con Ollama abierto:  python src/measure_resources.py
"""
import json
import platform
import sys
import threading
import time
from pathlib import Path

import rutas  # noqa: F401  (fija la raíz del proyecto)
import psutil

import build_latex
import build_notebook
import run_experiment as rx

N_PREGUNTAS = 3


def ollama_rss() -> int:
    total = 0
    for p in psutil.process_iter(["name", "memory_info"]):
        name = (p.info["name"] or "").lower()
        if ("ollama" in name or "llama-server" in name) and p.info["memory_info"]:
            total += p.info["memory_info"].rss
    return total


def unload_all() -> None:
    for m in rx.http("/api/ps").get("models", []):
        rx.http("/api/generate", {"model": m["name"], "keep_alive": 0})
    for _ in range(30):
        if not rx.http("/api/ps").get("models"):
            return
        time.sleep(1)


def main() -> None:
    docs = {d["doc_id"]: d for d in map(json.loads, open("data/corpus.jsonl", encoding="utf-8"))}
    qs = json.load(open("data/questions_dev.json", encoding="utf-8"))[:N_PREGUNTAS]
    msgs = [f"CONTEXT [{q['doc_id']}]:\n{docs[q['doc_id']]['text']}\n\nQUESTION: {q['question']}" for q in qs]
    faltan = [t for t in rx.MODELS if t not in {m["name"] for m in rx.http("/api/tags")["models"]}]
    if faltan:
        sys.exit("Faltan modelos. Ejecuta: " + " ; ".join(f"ollama pull {t}" for t in faltan))
    rows = []
    for tag in rx.MODELS:
        unload_all()
        time.sleep(2)
        base, peak, stop = psutil.virtual_memory().used, [0, 0], threading.Event()

        def sample():
            while not stop.is_set():
                peak[0] = max(peak[0], ollama_rss())
                peak[1] = max(peak[1], psutil.virtual_memory().used)
                time.sleep(0.2)

        t = threading.Thread(target=sample, daemon=True)
        t.start()
        try:
            for msg in msgs:
                rx.ask(tag, msg)
            ps = next((m for m in rx.http("/api/ps")["models"] if m["name"] == tag), {})
        finally:
            stop.set()
            t.join()
        rows.append({"model_tag": tag,
                     "ollama_size_gb": round(ps.get("size", 0) / 1e9, 2),
                     "ollama_vram_gb": round(ps.get("size_vram", 0) / 1e9, 2),
                     "rss_peak_gb": round(peak[0] / 1e9, 2),
                     "system_delta_gb": round((peak[1] - base) / 1e9, 2)})
        print(rows[-1])
        if not ps or not peak[0]:
            sys.exit("No se pudo leer la memoria de Ollama; no se guardó nada.")
    unload_all()
    out = {"date": time.strftime("%Y-%m-%d %H:%M"), "cpu": platform.processor(), "os": platform.platform(),
           "n_preguntas": N_PREGUNTAS, "ram_gb": round(psutil.virtual_memory().total / 1e9, 1), "models": rows}
    Path("results/resources.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Guardado results/resources.json")
    build_notebook.main()
    build_latex.main()


if __name__ == "__main__":
    try:
        main()
    except OSError as e:
        sys.exit(f"No hay conexión con Ollama en {rx.OLLAMA}: {e}")
