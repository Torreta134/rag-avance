"""Genera y ejecuta informe_avance.ipynb (evidencia reproducible; el informe escrito está en LaTeX)."""
import rutas  # noqa: F401  (fija la raíz del proyecto)
import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

CELLS = [
    ("md", """# Avance RAG: evidencia del experimento
**Benjamín Torres · Javier Uribe · Nicolás Almuna.** Electivo Profesional: Deep Learning, Universidad de Los Lagos.

Este notebook muestra los datos y resultados. El análisis escrito está en `Informe_Avance_RAG.pdf`.
Diseño: 20 preguntas de desarrollo × 3 modelos × 2 corridas = 120 respuestas."""),
    ("md", "## 1. Corpus y preguntas"),
    ("code", """import json, yaml, pandas as pd
from pathlib import Path
from IPython.display import Image, display
pd.set_option("display.max_colwidth", 120)
docs = pd.DataFrame([json.loads(l) for l in open("data/corpus.jsonl", encoding="utf-8")])
docs["palabras"] = docs["text"].str.split().str.len()
docs[["doc_id", "title", "palabras", "license"]]"""),
    ("code", """dev = pd.DataFrame(json.load(open("data/questions_dev.json", encoding="utf-8")))
dev[["qid", "doc_id", "answerable", "question", "gold_answers"]]"""),
    ("md", "## 2. Modelos, parámetros y equipo"),
    ("code", """cfg = yaml.safe_load(Path("config/models.yaml").read_text(encoding="utf-8"))
env = json.loads(Path("results/env.json").read_text(encoding="utf-8"))
print("Opciones:", cfg["options"])
print({k: v for k, v in env.items() if k != "models"})
pd.DataFrame(cfg["models"])"""),
    ("md", "## 3. Integridad de las 120 ejecuciones"),
    ("code", """runs = pd.read_csv("results/runs.csv")
assert len(runs) == 120 and not runs.duplicated(["model_tag", "qid", "run_idx"]).any()
print("Errores:", runs["error"].notna().sum(), "| contexto truncado:", runs["ctx_truncated"].sum(), "| salida cortada:", runs["output_cut"].sum())
print("Máximo prompt:", runs["prompt_tokens"].max(), "de 4096 | máximo generado:", runs["gen_tokens"].max(), "de 256")"""),
    ("md", "## 4. Resultados"),
    ("code", """pd.read_csv("results/metrics_by_model.csv").set_index("model_tag").T"""),
    ("code", """for p in sorted(Path("results/figures").glob("*.png")):
    display(Image(filename=str(p), width=800))"""),
    ("md", "### Memoria"),
    ("code", """rj = Path("results/resources.json")
pd.DataFrame(json.loads(rj.read_text(encoding="utf-8"))["models"]) if rj.exists() else 'Pendiente: python src/measure_resources.py'"""),
    ("md", "### Casos representativos"),
    ("code", """casos = runs[(runs["run_idx"] == 1) & runs["qid"].isin(["DEV04", "DEV10", "DEV13", "DEV15", "DEV16", "DEV18"])]
casos.sort_values("qid", kind="stable")[["qid", "model_tag", "answer_parsed", "evidence_parsed", "em", "f1", "cited_in_context", "evidence_supported", "human_label"]]"""),
    ("md", "## 5. Matriz de decisión y sensibilidad"),
    ("code", """display(pd.read_csv("results/decision_matrix.csv"))
pd.read_csv("results/sensitivity.csv")"""),
]


def main() -> None:
    nb = new_notebook(
        cells=[new_markdown_cell(t) if k == "md" else new_code_cell(t) for k, t in CELLS],
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    for i, c in enumerate(nb.cells):
        c["id"] = f"celda-{i:02d}"
    NotebookClient(nb, timeout=120).execute()
    nbformat.write(nb, "informe_avance.ipynb")
    print("Generado informe_avance.ipynb,", len(nb.cells), "celdas ejecutadas")


if __name__ == "__main__":
    main()
