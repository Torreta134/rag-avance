import csv
import json
import math
import re
import string
from collections import Counter, defaultdict
from pathlib import Path

import rutas  # noqa: F401  (fija la raíz del proyecto)

RAW_JSONL = Path("results/runs_raw.jsonl")
CORPUS_JSONL = Path("data/corpus.jsonl")
OUT_RUNS_CSV = Path("results/runs.csv")
OUT_METRICS_CSV = Path("results/metrics_by_model.csv")

EXTRA_PUNCT = "“”‘’…–—"
PUNCT_TABLE = str.maketrans("", "", string.punctuation + EXTRA_PUNCT)

# Revisión manual. Cada etiqueta vale solo para la respuesta exacta que se revisó:
# si se repite el experimento y el modelo contesta otra cosa, la fila queda como "revisar".
MANUAL_REVIEW = {
    (x["model_tag"], x["qid"], x["response"]): x["label"]
    for x in json.loads(Path("config/manual_review.json").read_text(encoding="utf-8"))
}


def squad_normalize(text: str) -> str:
    """Normalización estándar estilo SQuAD 2.0: minúsculas, sin puntuación, artículos ni espacios extra."""
    if not text:
        return ""
    text = text.lower().translate(PUNCT_TABLE)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_citation(text: str) -> str:
    """Normaliza cita y contexto sin espacios: "CO\\n2" (salto del JSON original) equivale a "CO2"."""
    if not text:
        return ""
    text = text.lower().translate(PUNCT_TABLE)
    return re.sub(r"\s+", "", text)


def evidence_supports(evidence: str, golds: list[str]) -> bool:
    """La oración citada contiene alguna respuesta de referencia (palabras completas)."""
    ev = f" {squad_normalize(evidence)} "
    return any(f" {squad_normalize(g)} " in ev for g in golds)


def tokens_outside(answer: str, context: str, question: str) -> list[str]:
    """Palabras de la respuesta ausentes del contexto y la pregunta (indicio de conocimiento previo)."""
    known = set(squad_normalize(context).split()) | set(squad_normalize(question).split())
    joined = normalize_for_citation(context)
    return [t for t in squad_normalize(answer).split()
            if t not in known and not (any(c.isdigit() for c in t) and t in joined)]


def exact_match(pred: str, golds: list[str]) -> float:
    np = squad_normalize(pred)
    return float(any(np == squad_normalize(g) for g in golds))


def token_f1(pred: str, golds: list[str]) -> float:
    ptoks = squad_normalize(pred).split()
    best = 0.0
    for g in golds:
        gtoks = squad_normalize(g).split()
        if not ptoks and not gtoks:
            best = max(best, 1.0)
            continue
        if not ptoks or not gtoks:
            continue
        common = Counter(ptoks) & Counter(gtoks)
        same = sum(common.values())
        if same == 0:
            continue
        prec = same / len(ptoks)
        rec = same / len(gtoks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return round(best, 4)


def parse_response(raw: str) -> tuple[str, str, bool, bool]:
    """Extrae (answer_parsed, evidence_parsed, abstained, format_ok) desde raw_response."""
    text = (raw or "").strip()
    ev_match = re.search(r"(?is)\bEVIDENCE\s*:\s*(.*)$", text)
    if ev_match:
        evidence = " ".join(ev_match.group(1).strip().split())
        ans_block = text[: ev_match.start()].strip()
    else:
        evidence = ""
        ans_block = text

    ans_match = re.search(r"(?is)\bANSWER\s*:\s*(.*)$", ans_block)
    has_answer_tag = ans_match is not None
    answer = " ".join((ans_match.group(1) if ans_match else ans_block).strip().split())

    abstained = "INSUFFICIENT_EVIDENCE" in text.upper()
    if abstained:
        answer = "INSUFFICIENT_EVIDENCE"
        format_ok = text.upper().strip() == "INSUFFICIENT_EVIDENCE"
    else:
        format_ok = bool(has_answer_tag and evidence)
    return answer, evidence, abstained, format_ok


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(s[lo], 3)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 3)


def main() -> None:
    docs = {
        d["doc_id"]: d["text"]
        for d in (json.loads(l) for l in CORPUS_JSONL.open(encoding="utf-8"))
    }
    norm_docs = {doc_id: normalize_for_citation(txt) for doc_id, txt in docs.items()}
    rows = [json.loads(l) for l in RAW_JSONL.open(encoding="utf-8") if l.strip()]
    failed = [r for r in rows if r["error"]]
    if failed:
        raise SystemExit(f"{len(failed)} llamadas con error en {RAW_JSONL}: vuelve a correr src/run_experiment.py")

    flat_rows = []
    for r in rows:
        ans, ev, abstained, format_ok = parse_response(r.get("raw_response", ""))
        answerable = bool(r["answerable"])
        golds = r.get("gold_answers", [])

        if answerable:
            em = 0.0 if abstained else exact_match(ans, golds)
            f1 = 0.0 if abstained else token_f1(ans, golds)
        else:
            em = 1.0 if abstained else 0.0
            f1 = 1.0 if abstained else 0.0

        abstention_correct = abstained == (not answerable)
        if abstained:
            cited_in_context = ""
        elif not ev:
            cited_in_context = False
        else:
            cited_in_context = normalize_for_citation(ev) in norm_docs[r["doc_id"]]

        # Respaldo: cita literal Y pertinente. Una pregunta sin respuesta no puede tener respaldo.
        supported = bool(answerable and cited_in_context is True and evidence_supports(ev, golds))
        outside = [] if abstained else tokens_outside(ans, docs[r["doc_id"]], r["question"])

        key = (r["model_tag"], r["qid"], r["raw_response"])
        if not answerable and abstained:
            human_label = "abstencion_correcta"
        elif answerable and em == 1.0:
            human_label = "correcto_exacto"
        else:
            human_label = MANUAL_REVIEW.get(key, "revisar")

        f = {k: v for k, v in r.items() if k not in ("options", "model_card", "env")}
        f["context_text"] = docs[r["doc_id"]]
        f["gold_answers"] = json.dumps(golds, ensure_ascii=False)
        f.update({"opt_" + k: v for k, v in r["options"].items()})
        f.update({"card_" + k: v for k, v in r["model_card"].items()})
        f.update({"env_" + k: v for k, v in r["env"].items()})
        f.update({
            "answer_parsed": ans,
            "evidence_parsed": ev,
            "abstained": abstained,
            "format_ok": format_ok,
            "em": em,
            "f1": f1,
            "abstention_correct": abstention_correct,
            "cited_in_context": cited_in_context,
            "evidence_supported": supported,
            "tokens_outside_context": " ".join(outside),
            "human_label": human_label,
        })
        flat_rows.append(f)

    cols = list(dict.fromkeys(k for row in flat_rows for k in row))
    with OUT_RUNS_CSV.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(flat_rows)

    # Resumen por modelo (global y separado carga vs inferencia)
    by_model = defaultdict(list)
    for row in flat_rows:
        by_model[row["model_tag"]].append(row)

    summary_rows = []
    for model_tag, mrows in by_model.items():
        ans_rows = [x for x in mrows if x["answerable"]]
        unans_rows = [x for x in mrows if not x["answerable"]]
        non_abst_rows = [x for x in mrows if not x["abstained"]]

        # Determinismo entre corrida 1 y corrida 2
        r1 = {x["qid"]: x["raw_response"] for x in mrows if x["run_idx"] == 1}
        r2 = {x["qid"]: x["raw_response"] for x in mrows if x["run_idx"] == 2}
        run_agreement = sum(1 for q in r1 if r1[q] == r2.get(q)) / max(len(r1), 1)

        # Latencia en caliente: se excluye toda llamada que cargó el modelo (load_s > 0.5 s)
        load_first = max(x["load_s"] for x in mrows)
        warm_rows = [x for x in mrows if x["load_s"] <= 0.5]
        eval_vals = [x["eval_s"] for x in warm_rows]
        total_warm_vals = [x["total_s"] for x in warm_rows]
        tps_vals = [x["tok_per_s"] for x in warm_rows]
        # Ollama reutiliza el prompt ya procesado (caché). Para comparar en justicia se toma la
        # primera vez que cada modelo ve cada documento: prompt + generación, sin carga.
        seen, fresh = set(), []
        for x in mrows:
            if x["doc_id"] not in seen:
                seen.add(x["doc_id"])
                fresh.append(x)

        summary_rows.append({
            "model_tag": model_tag,
            "n_total": len(mrows),
            "n_errors": sum(1 for x in mrows if x["error"]),
            "n_ctx_truncated": sum(1 for x in mrows if x["ctx_truncated"]),
            "n_output_cut": sum(1 for x in mrows if x["output_cut"]),
            "run1_run2_match_rate": round(run_agreement, 4),
            "format_ok_rate": round(sum(1 for x in mrows if x["format_ok"]) / len(mrows), 4),
            "em_overall": round(sum(x["em"] for x in mrows) / len(mrows), 4),
            "f1_overall": round(sum(x["f1"] for x in mrows) / len(mrows), 4),
            "em_answerable": round(sum(x["em"] for x in ans_rows) / len(ans_rows), 4),
            "f1_answerable": round(sum(x["f1"] for x in ans_rows) / len(ans_rows), 4),
            "unanswerable_abstention_rate": round(sum(1 for x in unans_rows if x["abstained"]) / len(unans_rows), 4),
            "over_abstention_rate": round(sum(1 for x in ans_rows if x["abstained"]) / len(ans_rows), 4),
            "cited_in_context_rate": round(
                sum(1 for x in non_abst_rows if x["cited_in_context"] is True) / max(len(non_abst_rows), 1), 4
            ),
            "evidence_supported_rate": round(sum(x["evidence_supported"] for x in ans_rows) / len(ans_rows), 4),
            "human_ok_rate": round(sum(x["human_label"] in (
                "correcto_exacto", "abstencion_correcta", "span_largo_o_formato", "gold_ruidoso_squad")
                for x in mrows) / len(mrows), 4),
            "n_prior_suspect": sum(bool(x["tokens_outside_context"]) for x in mrows),
            "n_nocache": len(fresh),
            "prompt_s_p50_nocache": percentile([x["prompt_eval_s"] for x in fresh], 50),
            "infer_s_p50_nocache": percentile([x["prompt_eval_s"] + x["eval_s"] for x in fresh], 50),
            "prompt_s_p50_run2": percentile([x["prompt_eval_s"] for x in mrows if x["run_idx"] == 2], 50),
            "load_s_first_call": round(load_first, 3),
            "eval_s_p50_warm": percentile(eval_vals, 50),
            "eval_s_p95_warm": percentile(eval_vals, 95),
            "total_s_p50_warm": percentile(total_warm_vals, 50),
            "total_s_p95_warm": percentile(total_warm_vals, 95),
            "tok_per_s_p50_warm": percentile(tps_vals, 50),
        })

    scols = list(summary_rows[0].keys())
    with OUT_METRICS_CSV.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=scols)
        w.writeheader()
        w.writerows(summary_rows)

    print("=== RESUMEN POR MODELO ===")
    for s in summary_rows:
        print(json.dumps(s, ensure_ascii=False))

    print("\n=== CASOS SIN ABSTENCION CON EM=0 (CORRIDA 1) ===")
    for row in flat_rows:
        if row["run_idx"] == 1 and not row["abstained"] and row["em"] == 0.0:
            print(
                f"{row['model_tag']} | {row['qid']} (ans={row['answerable']}, f1={row['f1']}, cited={row['cited_in_context']}): "
                f"pred={row['answer_parsed']!r} | gold={row['gold_answers']}"
            )


if __name__ == "__main__":
    main()
