"""Genera las tablas LaTeX desde results/*.csv, copia las figuras y compila informe_latex/main.tex."""
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import rutas  # noqa: F401  (fija la raíz del proyecto)
import pandas as pd

OUT = Path("informe_latex")
TAB = OUT / "tablas"
MODELS = ["llama3.2:1b", "gemma3:4b", "qwen2.5:3b"]
SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "−": "$-$", "…": r"\ldots{}"}


def esc(t) -> str:
    return re.sub(r"\s+", " ", "".join(SPECIAL.get(c, c) for c in str(t)))


def num(x, d=2) -> str:
    return f"{float(x):.{d}f}".replace(".", ",")


def pct(x) -> str:
    return f"{num(100 * float(x), 1).removesuffix(',0')}\\,\\%"


def table(name: str, spec: str, head: list, rows: list, size=r"\small", long=False) -> None:
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    h = " & ".join(rf"\textbf{{{c}}}" for c in head) + r" \\"
    if long:
        tex = f"{{{size}\n\\begin{{longtable}}{{{spec}}}\n\\toprule\n{h}\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n{body}\n\\end{{longtable}}}}\n"
    else:
        tex = f"{{{size}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{h}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}}}\n"
    (TAB / f"{name}.tex").write_text(tex, encoding="utf-8")


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    (OUT / "images").mkdir(exist_ok=True)
    for p in Path("results/figures").glob("*.png"):
        shutil.copy(p, OUT / "images")

    mt = pd.read_csv("results/metrics_by_model.csv").set_index("model_tag").loc[MODELS]
    runs = pd.read_csv("results/runs.csv")
    tt = [rf"\texttt{{{m}}}" for m in MODELS]
    line = lambda lbl, col, f: [lbl] + [f(mt.loc[m, col]) for m in MODELS]

    table("calidad", "lrrr", ["Métrica"] + tt, [
        line("Exact Match, 16 respondibles", "em_answerable", pct),
        line("F1 por tokens, 16 respondibles", "f1_answerable", num),
        line("Exact Match, las 20", "em_overall", pct),
        line("Aciertos con pauta manual, las 20", "human_ok_rate", pct),
        line("Cita literal (respuestas no abstenidas)", "cited_in_context_rate", pct),
        line("Cita literal y pertinente, 16 respondibles", "evidence_supported_rate", pct),
        line("Abstención, 4 no respondibles", "unanswerable_abstention_rate", pct),
        line("Abstención indebida, 16 respondibles", "over_abstention_rate", pct),
        line("Formato correcto, las 20", "format_ok_rate", pct),
        line("Coincidencia entre corridas 1 y 2", "run1_run2_match_rate", pct)])
    sec = lambda x: num(x) + r"\,s"
    table("latencia", "lrrr", ["Medición"] + tt, [
        line("Carga del modelo (primera llamada)", "load_s_first_call", sec),
        line("Lectura del prompt, documento nuevo (p50)", "prompt_s_p50_nocache", sec),
        line("Lectura del prompt, corrida 2 con caché (p50)", "prompt_s_p50_run2", sec),
        line("Generación (p50)", "eval_s_p50_warm", sec),
        line("Generación (p95)", "eval_s_p95_warm", sec),
        line(r"\textbf{Inferencia total sin caché (p50)}", "infer_s_p50_nocache", sec),
        line("Tokens por segundo (p50)", "tok_per_s_p50_warm", lambda x: num(x, 1))])

    dm = pd.read_csv("results/decision_matrix.csv").set_index("model_tag")
    crit = [("calidad", "Calidad", "30"), ("respaldo", "Respaldo documental", "20"), ("abstencion", "Abstención", "20"),
            ("latencia", "Latencia", "15"), ("recursos", "Recursos", "10"), ("licencia", "Licencia", "5")]
    table("matriz", "lrrrr", ["Criterio", "Peso"] + tt,
          [[n, p + r"\,\%"] + [num(dm.loc[m, c]) for m in MODELS] for c, n, p in crit]
          + [[r"\midrule \textbf{Total ponderado}", r"100\,\%"] + [rf"\textbf{{{num(dm.loc[m, 'total'])}}}" for m in MODELS]])
    sens = pd.read_csv("results/sensitivity.csv")
    table("sensibilidad", "lrrr", ["Escenario"] + tt,
          [[r["escenario"]] + [rf"\textbf{{{num(r[m])}}}" if r[m] == max(r[k] for k in MODELS) else num(r[m]) for m in MODELS]
           for _, r in sens.iterrows()])

    docs = [json.loads(l) for l in Path("data/corpus.jsonl").open(encoding="utf-8")]
    table("corpus", "llr@{\\hspace{1.5cm}}llr", ["ID", "Artículo", "Palabras"] * 2,
          [sum(([d["doc_id"], esc(d["title"].replace("_", " ")), str(len(d["text"].split()))] for d in (docs[i], docs[i + 6])), [])
           for i in range(6)])

    qs = json.loads(Path("data/questions_dev.json").read_text(encoding="utf-8"))
    table("preguntas", "@{}l l p{6.2cm} p{7.4cm}@{}", ["ID", "Doc.", "Pregunta", "Respuesta de referencia"],
          [[q["qid"], q["doc_id"], esc(q["question"]),
            esc(min(q["gold_answers"], key=len) if len(q["gold_answers"][0]) > 60 else " / ".join(q["gold_answers"][:2])) if q["answerable"]
            else r"\textit{Sin respuesta.} " + esc(q["absence_justification"].split(" (respuesta engañosa")[0])] for q in qs],
          r"\scriptsize", long=True)

    r1 = runs[runs["run_idx"] == 1]
    mark = {"correcto_exacto": "EM", "abstencion_correcta": "AB", "span_largo_o_formato": "SF", "gold_ruidoso_squad": "RR",
            "error_extraccion_contexto": "EE", "fallo_abstencion": "FA", "revisar": "?"}
    rows = []
    for q in qs:
        row = [q["qid"]]
        for m in MODELS:
            x = r1[(r1.qid == q["qid"]) & (r1.model_tag == m)].iloc[0]
            a = str(x["answer_parsed"])
            a = a if len(a) <= 75 else a[:72].rsplit(" ", 1)[0] + "…"
            row.append(rf"\textbf{{{mark[x['human_label']]}}} " + esc(a.replace("INSUFFICIENT_EVIDENCE", "(se abstiene)")))
        rows.append(row)
    table("respuestas", r"@{}l >{\raggedright\arraybackslash}p{4.9cm} >{\raggedright\arraybackslash}p{4.9cm} >{\raggedright\arraybackslash}p{4.4cm}@{}",
          ["ID"] + tt, rows, r"\footnotesize", long=True)

    rj = Path("results/resources.json")
    if rj.exists():
        d = json.loads(rj.read_text(encoding="utf-8"))
        table("recursos", "lrrr", ["Modelo", "Memoria según Ollama", "Pico RAM del proceso", "Alza de RAM del sistema"],
              [[rf"\texttt{{{x['model_tag']}}}"] + [num(x[k]) + r"\,GB" for k in ("ollama_size_gb", "rss_peak_gb", "system_delta_gb")]
               for x in d["models"]])
        (TAB / "recursos_nota.tex").write_text(
            f"Medición del {esc(d['date'])} con {d["n_preguntas"]} preguntas por modelo, en un equipo con {num(d['ram_gb'], 1)}\\,GB de RAM ({esc(d['os'])}).\n",
            encoding="utf-8")

    # Paquete para Overleaf, siempre al día
    with zipfile.ZipFile("informe_latex_overleaf.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.suffix in {".tex", ".png"}:
                z.write(p, p.relative_to(OUT).as_posix())

    if shutil.which("pdflatex"):
        for _ in range(3):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=OUT,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode:
                raise SystemExit("Error de LaTeX:\n" + r.stdout[-1500:])
        shutil.copy(OUT / "main.pdf", "Informe_Avance_RAG.pdf")
        print("Compilado: Informe_Avance_RAG.pdf")
    else:
        print("Tablas listas. No hay pdflatex instalado: sube informe_latex_overleaf.zip a Overleaf (New Project > Upload Project) y compila.")


if __name__ == "__main__":
    main()
