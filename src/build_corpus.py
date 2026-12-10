import json, random, re, hashlib, sys
from pathlib import Path

import rutas  # noqa: F401  (fija la raíz del proyecto)

SEED = 42
random.seed(SEED)
if not Path("data/dev-v2.0.json").exists():
    sys.exit("Falta data/dev-v2.0.json (ver data/raw/README.md)")
data = json.load(open("data/dev-v2.0.json", encoding="utf-8"))["data"]

def norm(t): return re.sub(r"\s+", " ", t.strip().lower())

cands = []
for art in data:
    for p in art["paragraphs"]:
        n_words = len(p["context"].split())
        ans = [q for q in p["qas"] if not q["is_impossible"]]
        imp = [q for q in p["qas"] if q["is_impossible"]]
        if 80 <= n_words <= 250 and len(ans) >= 3 and len(imp) >= 1:
            cands.append((art["title"], p, ans, imp))
random.shuffle(cands)

chosen, titles, hashes = [], set(), set()
for title, p, ans, imp in cands:
    h = hashlib.sha256(norm(p["context"]).encode()).hexdigest()
    if title in titles or h in hashes: continue
    titles.add(title); hashes.add(h); chosen.append((title, p, ans, imp))
    if len(chosen) == 12: break

def sentence_of(ctx, start):
    pos = 0
    for s in re.split(r"(?<!\bi\.e\.)(?<!\bet al\.)(?<!\bY\.)(?:(?<=[.!?])|(?<=[.!?][\"”]))\s+", ctx):
        i = ctx.find(s, pos)
        if i <= start < i + len(s): return s
        pos = i + len(s)
    return ""

corpus, answerable, unanswerable = [], [], []
for i, (title, p, ans, imp) in enumerate(chosen, 1):
    doc_id = f"DOC{i:02d}"
    corpus.append({"doc_id": doc_id, "title": title, "text": p["context"].strip(),
                   "source": "SQuAD 2.0 dev-v2.0.json",
                   "url": "https://rajpurkar.github.io/SQuAD-explorer/",
                   "access_date": "2026-12-06", "license": "CC BY-SA 4.0"})
    k = 3 if i <= 8 else 2
    for q in random.sample(ans, k):
        golds = sorted({a["text"] for a in q["answers"]})
        answerable.append({"doc_id": doc_id, "question": q["question"], "answerable": True,
            "gold_answers": golds, "evidence_span": sentence_of(p["context"], q["answers"][0]["answer_start"])})
    if i <= 8:
        q = random.choice(imp)
        pl = [a["text"] for a in q.get("plausible_answers", [])]
        unanswerable.append({"doc_id": doc_id, "question": q["question"], "answerable": False,
            "gold_answers": [], "evidence_span": "",
            "absence_justification": f"TODO: el contexto no dice esto. (SQuAD sugiere: {pl})"})

random.shuffle(answerable); random.shuffle(unanswerable)
dev = answerable[:16] + unanswerable[:4]
test = answerable[16:] + unanswerable[4:]
for name, qs in (("dev", dev), ("test", test)):
    random.shuffle(qs)
    # Conserva lo revisado a mano si el archivo ya existe
    path = Path(f"data/questions_{name}.json")
    prev = ({(q["doc_id"], q["question"]): q for q in json.loads(path.read_text(encoding="utf-8"))}
            if path.exists() else {})
    for j, q in enumerate(qs, 1):
        q["qid"] = f"{name.upper()}{j:02d}"; q["split"] = name
        old = prev.get((q["doc_id"], q["question"]), {})
        if not old.get("absence_justification", "TODO").startswith("TODO"):
            q["absence_justification"] = old["absence_justification"]
        if old.get("evidence_reviewed"):
            q["evidence_span"], q["evidence_reviewed"] = old["evidence_span"], True
    json.dump(qs, open(f"data/questions_{name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

with open("data/corpus.jsonl", "w", encoding="utf-8") as f:
    for d in corpus: f.write(json.dumps(d, ensure_ascii=False) + "\n")
print(len(corpus), "documentos;", len(dev), "dev;", len(test), "test")
