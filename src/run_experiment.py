import json, time, hashlib, platform, sys, csv, argparse, os
import urllib.request
from pathlib import Path

import rutas  # noqa: F401  (fija la raíz del proyecto)
import yaml

# 127.0.0.1 y no "localhost": en Windows "localhost" intenta primero IPv6 y suma ~2 s por llamada.
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
# Única fuente de verdad: config/models.yaml y config/prompt_v1.txt
CFG = yaml.safe_load(Path("config/models.yaml").read_text(encoding="utf-8"))
MODELS = [m["tag"] for m in CFG["models"]]
OPTIONS = CFG["options"]
N_RUNS = CFG["protocol"]["n_runs"]
SYSTEM = Path(CFG["protocol"]["prompt_file"]).read_text(encoding="utf-8")
PROMPT_SHA = hashlib.sha256(SYSTEM.encode()).hexdigest()
if PROMPT_SHA != CFG["protocol"]["prompt_sha256"]:
    sys.exit("El prompt cambió respecto del congelado en config/models.yaml; no se ejecuta.")

def http(path, payload=None, timeout=600):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def env_info():
    info = {"ollama_version": http("/api/version")["version"],
            "os": platform.platform(), "python": sys.version.split()[0],
            "cpu": platform.processor()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        info["ram_gb"] = None
    return info

def model_card(tag):
    s = http("/api/show", {"model": tag})
    d = s.get("details", {})
    return {"family": d.get("family"), "parameter_size": d.get("parameter_size"),
            "quantization": d.get("quantization_level"),
            "license_head": (s.get("license") or "")[:150].replace("\n", " ")}

def done_keys(path):
    """Claves ya respondidas. Las filas con error se descartan para que se reintenten."""
    if not path.exists(): return set()
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = [r for r in rows if not r["error"]]
    if any(r["prompt_sha"] != PROMPT_SHA[:12] or r["options"] != OPTIONS for r in ok):
        sys.exit(f"{path} viene de otro prompt/configuración. Muévelo antes de ejecutar.")
    if len(ok) < len(rows):
        with path.open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in ok)
        print(f"Se reintentarán {len(rows) - len(ok)} filas con error.")
    return {(r["model_tag"], r["qid"], r["run_idx"]) for r in ok}

def ask(tag, user_msg):
    payload = {"model": tag, "stream": False, "options": OPTIONS,
               "messages": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": user_msg}]}
    t0 = time.perf_counter()
    res = http("/api/chat", payload)
    res["_wall_s"] = time.perf_counter() - t0
    return res

def export_csv(jsonl_path, csv_path):
    rows = [json.loads(l) for l in jsonl_path.open(encoding="utf-8")]
    flat = []
    for r in rows:
        f = {k: v for k, v in r.items() if k not in ("options", "model_card", "env")}
        f["gold_answers"] = json.dumps(r["gold_answers"], ensure_ascii=False)
        f.update({"opt_" + k: v for k, v in r["options"].items()})
        f.update({"card_" + k: v for k, v in r["model_card"].items()})
        f.update({"env_" + k: v for k, v in r["env"].items()})
        flat.append(f)
    cols = list(dict.fromkeys(k for f in flat for k in f))
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(flat)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="prueba corta: 2 preguntas, 1 corrida")
    args = ap.parse_args()
    out = Path("results/trial.jsonl" if args.trial else "results/runs_raw.jsonl")
    out.parent.mkdir(exist_ok=True)

    docs = {d["doc_id"]: d for d in map(json.loads, open("data/corpus.jsonl", encoding="utf-8"))}
    qs = json.load(open("data/questions_dev.json", encoding="utf-8"))  # solo DEV, nunca test
    if args.trial: qs, n_runs = qs[:2], 1
    else:
        n_runs = N_RUNS
        assert len(qs) == 20 and sum(q["answerable"] for q in qs) == 16

    prompt_sha = PROMPT_SHA[:12]
    try:
        env = env_info()
    except OSError as e:
        sys.exit(f"No hay conexión con Ollama en {OLLAMA} ({e}). Abre Ollama y reintenta.")
    done = done_keys(out)
    total = len(MODELS) * n_runs * len(qs)
    n = 0
    for tag in MODELS:                      # modelo por modelo: evita recargas
        card = model_card(tag)
        for run_idx in range(1, n_runs + 1):
            for q in qs:
                n += 1
                key = (tag, q["qid"], run_idx)
                if key in done: continue
                ctx = docs[q["doc_id"]]["text"]
                user_msg = f"CONTEXT [{q['doc_id']}]:\n{ctx}\n\nQUESTION: {q['question']}"
                row = {"model_tag": tag, "run_idx": run_idx, "qid": q["qid"], "split": "dev",
                       "answerable": q["answerable"], "doc_id": q["doc_id"],
                       "question": q["question"], "gold_answers": q["gold_answers"],
                       "context_sha": hashlib.sha256(ctx.encode()).hexdigest()[:12],
                       "prompt_sha": prompt_sha, "options": OPTIONS, "model_card": card,
                       "env": env, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "error": None}
                try:
                    r = ask(tag, user_msg)
                    ev = max(r["eval_duration"] / 1e9, 1e-9)
                    row.update({
                        "raw_response": r["message"]["content"],
                        "done_reason": r.get("done_reason"),
                        "wall_s": round(r["_wall_s"], 3),
                        "total_s": round(r["total_duration"] / 1e9, 3),
                        "load_s": round(r["load_duration"] / 1e9, 3),
                        "prompt_eval_s": round(r.get("prompt_eval_duration", 0) / 1e9, 3),
                        "eval_s": round(ev, 3),
                        "prompt_tokens": r.get("prompt_eval_count", 0),
                        "gen_tokens": r["eval_count"],
                        "tok_per_s": round(r["eval_count"] / ev, 2),
                        "ctx_truncated": r.get("prompt_eval_count", 0) >= OPTIONS["num_ctx"] - 8,
                        "output_cut": r.get("done_reason") == "length"})
                    print(f"[{n}/{total}] {tag} run{run_idx} {q['qid']} "
                          f"carga={row['load_s']}s gen={row['eval_s']}s")
                except Exception as e:      # se registra el error y se sigue
                    row["error"] = repr(e)
                    print(f"[{n}/{total}] {tag} run{run_idx} {q['qid']} ERROR {e!r}")
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        try: http("/api/generate", {"model": tag, "keep_alive": 0})  # liberar RAM
        except Exception: pass
    export_csv(out, out.with_suffix(".csv"))
    print("Listo. Archivos en", out, "y", out.with_suffix(".csv"))

if __name__ == "__main__":
    main()
