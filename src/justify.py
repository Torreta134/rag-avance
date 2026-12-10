import json

import rutas  # noqa: F401  (fija la raíz del proyecto)

docs = {d["doc_id"]: d for d in map(json.loads, open("data/corpus.jsonl", encoding="utf-8"))}

for name in ("dev", "test"):
    path = f"data/questions_{name}.json"
    qs = json.load(open(path, encoding="utf-8"))
    for q in qs:
        if q["answerable"] or not q["absence_justification"].startswith("TODO"):
            continue
        suggested = q["absence_justification"].split("SQuAD sugiere: ")[-1].rstrip(")")
        print("\n" + "=" * 70)
        print(f"{q['qid']} ({q['doc_id']})")
        print("PREGUNTA:", q["question"])
        print("\nPÁRRAFO:\n" + docs[q["doc_id"]]["text"])
        print("\n(Una respuesta engañosa que SQuAD sugiere:", suggested + ")")
        j = input("\nEscribe por qué el párrafo NO responde esto (Enter = saltar): ").strip()
        if j:
            q["absence_justification"] = j + " (respuesta engañosa de SQuAD: " + suggested + ")"
    json.dump(qs, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\nListo.")
