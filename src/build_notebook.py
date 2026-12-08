import base64
import html
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

NB_PATH = Path("informe_avance.ipynb")
HTML_PATH = Path("informe_avance.html")


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()[:-1]] + ([source.splitlines()[-1]] if source.splitlines() else []),
    }


def code_cell(source: str, namespace: dict, exec_count: int) -> dict:
    buf = io.StringIO()
    with redirect_stdout(buf):
        exec(source, namespace)
    out_text = buf.getvalue()
    outputs = []
    if out_text:
        outputs.append({
            "name": "stdout",
            "output_type": "stream",
            "text": [line + "\n" for line in out_text.splitlines()],
        })
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs,
        "source": [line + "\n" for line in source.splitlines()[:-1]] + ([source.splitlines()[-1]] if source.splitlines() else []),
    }


def img_cell(fig_path: Path, exec_count: int) -> dict:
    src = f"from IPython.display import Image, display\ndisplay(Image(filename='{fig_path.as_posix()}'))"
    b64 = base64.b64encode(fig_path.read_bytes()).decode("ascii")
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": [
            {
                "data": {"image/png": b64, "text/plain": [f"<IPython.core.display.Image object ({fig_path.name})>"]},
                "metadata": {},
                "output_type": "display_data",
            }
        ],
        "source": [line + "\n" for line in src.splitlines()[:-1]] + [src.splitlines()[-1]],
    }


CELLS_SPEC = [
    ("md", """# Informe de Avance — Selección de LLM Local para Pipeline RAG

**Electivo Deep Learning · Diciembre 2026**  
**Repositorio:** `rag-avance` · **Split evaluado:** `dev` (20 preguntas × 3 modelos × 2 corridas = 120 respuestas)

> **Declaraciones metodológicas obligatorias:**
> 1. **Idioma:** Corpus, preguntas y *system prompt* en inglés (SQuAD 2.0); análisis e informe en español (sin traducción para evitar ruido semántico).
> 2. **Posible contaminación:** SQuAD 2.0 es anterior al preentrenamiento de los modelos evaluados, por lo que pudo estar en su entrenamiento; por eso se exige cita literal (`EVIDENCE`) y se revisa manualmente si hubo uso de conocimiento previo.
> 3. **Prevención de fuga de datos:** `data/questions_test.json` (20 preguntas) permanece congelado y **no fue cargado ni utilizado** en ningún ajuste o selección del Avance.
> 4. **Alcance sin recuperación:** En esta etapa cada pregunta recibe su párrafo de oro (`DOC01`–`DOC12`). No se miden fallos de *retrieval* todavía; todo error observado corresponde a generación, formato, abstención o ruido del propio dataset."""),

    ("md", """## 1. Problemática, Usuarios, Objetivo y Corpus

### 1.1 Problemática, usuarios y objetivo
- **Problemática:** Al desplegar asistentes de preguntas y respuestas sobre documentación técnica o académica en equipos con recursos limitados (`8 GB RAM`, sin GPU dedicada), los modelos pequeños pueden alucinar respuestas plausibles cuando el contexto no contiene la información solicitada o responder desde memoria paramétrica sin respaldo documental.
- **Usuarios objetivo:** Estudiantes, investigadores o equipos técnicos que requieren consultar documentos locales con privacidad, latencia predecible en CPU y trazabilidad literal de la fuente.
- **Objetivo del Avance:** Comparar de forma controlada tres LLMs locales ejecutados en **Ollama** (de 3 organizaciones distintas y distintos tamaños) en capacidad extractiva, abstención ante evidencia insuficiente, fidelidad de cita literal y latencia/consumo, para seleccionar el modelo generador base mediante una matriz de decisión ponderada.

### 1.2 Fuentes, licencia, limpieza y partición `dev` / `test`
- **Fuente:** SQuAD 2.0 (`dev-v2.0.json`, 35 artículos y 1,204 párrafos), URL oficial <https://rajpurkar.github.io/SQuAD-explorer/>, fecha de acceso `2026-12-06`, licencia **CC BY-SA 4.0**.
- **Criterios de selección (`src/build_corpus.py`, `SEED = 42`):**
  - Filtrado de párrafos entre **80 y 250 palabras** con al menos 3 preguntas respondibles y 1 no respondible (1,044 candidatos).
  - Deduplicación por título de artículo y hash SHA-256 normalizado hasta obtener **12 documentos** (`DOC01`–`DOC12`, entre 90 y 190 palabras, promedio 119.25 palabras).
- **Partición:** De las 40 preguntas muestreadas (32 respondibles + 8 no respondibles), se construyen **20 `dev` (16+4)** en `data/questions_dev.json` y **20 `test` (16+4)** en `data/questions_test.json` (reservadas y congeladas para la Entrega Final). Todas las preguntas no respondibles tienen `absence_justification` verificada manualmente."""),

    ("code", """import json, pandas as pd, yaml
from pathlib import Path

docs = [json.loads(l) for l in Path("data/corpus.jsonl").open(encoding="utf-8")]
corpus_df = pd.DataFrame([
    {"doc_id": d["doc_id"], "title": d["title"], "palabras": len(d["text"].split()), "licencia": d["license"]}
    for d in docs
])
print(f"Documentos en corpus: {len(corpus_df)} | Palabras min/prom/max: "
      f"{corpus_df['palabras'].min()} / {corpus_df['palabras'].mean():.2f} / {corpus_df['palabras'].max()}")
print(corpus_df.to_string(index=False))"""),

    ("md", """## 2. Ficha Técnica de los Modelos y Entorno de Ejecución

Se seleccionaron 3 modelos de **3 organizaciones distintas** (Meta, Google, Alibaba Cloud) y distintos tamaños (`1.2B`, `3.1B`, `3.9B`) acordes al perfil de `8 GB RAM` sin GPU dedicada.

- **Modo de razonamiento:** *no aplicable* en los tres modelos (ninguno tiene pensamiento extendido activo).
- **Parámetros de decodificación:** `temperature=0`, `seed=42`, `num_ctx=4096`, `num_predict=256`. Los parámetros `top_p=0.9` y `top_k=40` se fijan explícitamente en `config/models.yaml`, pero se declaran **no aplicables** bajo decodificación determinista (*greedy*, `temperature=0`)."""),

    ("code", """env = json.loads(Path("results/env.json").read_text(encoding="utf-8"))
cfg = yaml.safe_load(Path("config/models.yaml").read_text(encoding="utf-8"))

print(f"SO: {env['os']} | CPU: {env['cpu_model']} | RAM: {env['ram_gb']} GB")
print(f"GPU: {env['gpu']}")
print(f"Ollama: {env['ollama_version']} | Python: {env['python']}")
print(f"Opciones fijas: {cfg['options']}\\n")

models_df = pd.DataFrame([
    {
        "Etiqueta": m["tag"],
        "Nombre": m["name"],
        "Desarrollador": m["developer"],
        "ID Ollama": m["ollama_id"],
        "Parámetros": m["parameter_size"],
        "Cuantización": m["quantization"],
        "Disco": m["size_on_disk"],
        "Razonamiento": m["reasoning_mode"],
        "Licencia": m["license"],
    }
    for m in cfg["models"]
])
print(models_df.to_string(index=False))"""),

    ("md", """## 3. Protocolo Experimental

- **Mismos contextos e instrucciones:** Cada modelo recibió exactamente los mismos 20 ítems de `data/questions_dev.json` junto al párrafo de oro correspondiente en `data/corpus.jsonl` y el mismo *system prompt* congelado (`config/prompt_v1.txt`, SHA-256 `59f4c198b6b1a7247b47ba52ffeb29ab6d2d1e465752cc4760dc365006ad5ac2`).
- **Abstención obligatoria:** Si el contexto no contiene la respuesta, el modelo debe responder exactamente `INSUFFICIENT_EVIDENCE`; en caso contrario, debe devolver dos líneas: `ANSWER:` (span mínimo) y `EVIDENCE:` (una oración literal del contexto).
- **Opciones idénticas y determinismo:** `temperature=0`, `seed=42`, `num_ctx=4096`, `num_predict=256` (`top_p=0.9` y `top_k=40` fijados explícitamente aunque no aplican en *greedy*). No hubo diferencias de configuración entre modelos.
- **2 corridas por modelo (120 llamadas en total):** Ejecutadas secuencialmente modelo por modelo (`src/run_experiment.py`), liberando RAM entre modelos (`keep_alive=0`).
- **Verificación de integridad, truncamiento y separación carga vs inferencia:** En las 120 filas se verificó `error=None`, `ctx_truncated=False` (máximo observado muy por debajo de `num_ctx=4096`) y `output_cut=False`. La primera llamada de cada modelo absorbe `load_s` (4.01 s – 10.12 s), por lo que las métricas de latencia en caliente (`eval_s` p50/p95 y `tok/s`) excluyen esa primera carga."""),

    ("code", """runs = pd.read_csv("results/runs.csv")
print("Total filas:", len(runs))
print("Errores:", runs["error"].notna().sum(),
      "| ctx_truncated:", int(runs["ctx_truncated"].sum()),
      "| output_cut:", int(runs["output_cut"].sum()))
print("Max prompt_tokens:", int(runs["prompt_tokens"].max()), "/ num_ctx:", int(runs["opt_num_ctx"].iloc[0]))
print("Max gen_tokens:", int(runs["gen_tokens"].max()), "/ num_predict:", int(runs["opt_num_predict"].iloc[0]))

for m, sub in runs.groupby("model_tag", sort=False):
    first_load = sub.iloc[0]["load_s"]
    rest_max_load = sub.iloc[1:]["load_s"].max()
    print(f"  {m}: load_s 1a llamada = {first_load:.3f}s | max load_s resto = {rest_max_load:.3f}s")"""),

    ("md", """## 4. Resultados Cuantitativos, Gráficos y Casos Cualitativos

### 4.1 Tabla comparativa de métricas"""),

    ("code", """metrics = pd.read_csv("results/metrics_by_model.csv")
cols_show = [
    "model_tag", "em_overall", "f1_overall", "em_answerable", "f1_answerable",
    "unanswerable_abstention_rate", "over_abstention_rate", "cited_in_context_rate",
    "format_ok_rate", "load_s_first_call", "eval_s_p50_warm", "eval_s_p95_warm",
    "tok_per_s_p50_warm", "run1_run2_match_rate"
]
print(metrics[cols_show].to_string(index=False))"""),

    ("md", """**Hallazgos cuantitativos clave:**
- **Determinismo total:** Con `temperature=0` y `seed=42`, las corridas 1 y 2 coincidieron al **100%** en los tres modelos (`variabilidad = 0`).
- **Calidad y respaldo:** `qwen2.5:3b` lidera con **EM global = 0.65** (**0.75** en las 16 respondibles), **F1 global = 0.6929** (**0.8036** en respondibles) y **100% de citas válidas en contexto** (`cited_in_context_rate = 1.0`). `gemma3:4b` logra buen F1 (`0.5819` global / `0.7274` en respondibles), pero su tendencia a devolver spans más largos penaliza su EM (`0.35`). `llama3.2:1b` no respetó el formato `ANSWER:`/`EVIDENCE:` (`format_ok_rate = 0.0`), logrando solo `10%` de citas verificables y `EM = 0.30`.
- **Abstención:** `qwen2.5:3b` fue el **único modelo capaz de abstenerse** (`25%`, acertando `DEV16`, con `0%` de sobre-abstención en las 16 respondibles). Ni `llama3.2:1b` ni `gemma3:4b` se abstuvieron en las 4 preguntas trampa (`0%`).
- **Latencia y carga:** `llama3.2:1b` es el más rápido en caliente (`0.87 s` p50, `13.0 tok/s`), mientras `qwen2.5:3b` (`4.29 s` p50, `10.71 tok/s`) y `gemma3:4b` (`4.42 s` p50, `9.61 tok/s`) tienen tiempos de generación similares, aunque `gemma3:4b` tarda más en evaluación de prompt (`5.90 s` p50 vs `0.58 s` de `qwen2.5:3b`) y carga inicial (`10.12 s`).
- **Recursos y limitación declarada:** Los tamaños en disco (`1.3 GB`, `1.9 GB` y `3.4 GB`) caben dentro de los `7.9 GB` de RAM total del equipo; se declara como limitación que no se registró el pico instantáneo de RAM por llamada (`ollama ps`) durante la inferencia, evaluándose la huella de recursos mediante peso en disco, tamaño de parámetros y latencia de carga/evaluación en CPU.

### 4.2 Visualizaciones"""),

    ("img", Path("results/figures/01_quality_metrics.png")),
    ("img", Path("results/figures/02_latency_p50_p95.png")),
    ("img", Path("results/figures/03_load_vs_inference.png")),
    ("img", Path("results/figures/04_human_error_breakdown.png")),

    ("md", """### 4.3 Revisión manual y 6 casos cualitativos
En la revisión manual de todas las respuestas no abstenidas con `em = 0`, **no se detectó uso de conocimiento previo externo (`used_prior_knowledge = False`)**: los errores provienen de falta de abstención ante preguntas trampa, spans demasiado largos, selección de una oración vecina dentro del contexto o etiquetas ruidosas del propio SQuAD 2.0.

1. **Caso `DEV04` (Acierto y contraste de concisión — `DOC05`):** Ante *"When did Germanic tribes cross the Rhine to migrate?"* (`gold: ["5th century", "Migration period"]`), `qwen2.5:3b` extrajo el span exacto `"5th century"` (`EM=1`), `gemma3:4b` añadió la preposición `"by the 5th century"` (`EM=0, F1=0.80`) y `llama3.2:1b` dio `"5th century"` pero omitió el marcador `ANSWER:`.
2. **Caso `DEV16` (Abstención exitosa vs fallo de abstención — `DOC01`):** *"What is CO?"* (no respondible; el texto menciona `CO2`, no `CO`). `qwen2.5:3b` fue el único en emitir `INSUFFICIENT_EVIDENCE` (aunque agregó una línea `EVIDENCE:` adicional). `gemma3:4b` y `llama3.2:1b` cayeron en la trampa y respondieron `carbon dioxide (CO2)` / `CO2`.
3. **Caso `DEV15` (Tergiversación del contexto en modelo 1B — `DOC03`):** *"Who did Robert lead agains Dyrrachium in 1107?"* (no respondible; el texto dice que los normandos iban bajo el mando de *"Bohemond, Robert's son"*). `llama3.2:1b` fabricó *"Robert led Bohemond against Dyrrachium in 1107."*, invirtiendo la relación del párrafo; `gemma3:4b` y `qwen2.5:3b` respondieron `Bohemond` sin abstenerse.
4. **Caso `DEV10` (Error de entidad y efecto de salto de línea `CO\\n2` — `DOC01`):** *"In what compound is oxygen found in small amounts in the atmosphere?"* (`gold: ["carbon dioxide"]`). `llama3.2:1b` confundió compuestos y respondió `"Silica (SiO2)"` (presente en la corteza terrestre, no en la atmósfera). `qwen2.5:3b` respondió `"CO 2"` y `gemma3:4b` `"carbon dioxide (CO2)"`; además, como `DOC01` contiene literalmente `CO\\n2`, al normalizar `CO2` sin salto de línea `gemma3:4b` registró `cited_in_context=False` estricto en `DEV10` y `DEV16` (falso negativo de coincidencia de texto, no alucinación).
5. **Caso `DEV13` (Etiqueta ruidosa en SQuAD 2.0 — `DOC07`):** *"X.25 uses what type network type"*. El párrafo dice textualmente: *"In the virtual call system, the network guarantees sequenced delivery... The X.25 protocol suite uses this network type."* Tanto `qwen2.5:3b` (`"virtual call system"`) como `gemma3:4b` (`"the virtual call system"`) respondieron correctamente según el documento y citaron la oración exacta, pero el *gold* de SQuAD (`["UDP", "User Datagram Protocol", "the datagram model"]`) los penalizó con `EM=0`. `llama3.2:1b`, en cambio, sí se equivocó respondiendo `"X.25 uses the datagram network type."`.
6. **Caso `DEV09` (Confusión entre oraciones adyacentes — `DOC11`):** *"Along with Stephenson and Walschaerts, what is an example of a simple motion?"* (`gold: ["Joy"]`). `gemma3:4b` respondió `"Stephenson, Joy and Walschaerts motions"` (`F1=0.33`, cita la oración anterior al span), mientras `llama3.2:1b` y `qwen2.5:3b` extrajeron `"poppet valve gears"` de la oración inmediatamente posterior."""),

    ("code", """r1 = runs[runs["run_idx"] == 1]
cases = r1[r1["qid"].isin(["DEV04", "DEV09", "DEV10", "DEV13", "DEV15", "DEV16"])][
    ["qid", "model_tag", "answerable", "answer_parsed", "em", "f1", "cited_in_context", "human_label"]
]
print(cases.to_string(index=False))"""),

    ("md", """## 5. Matriz de Decisión Ponderada, Modelo Elegido y Compromisos

Los criterios ponderan calidad extractiva (`30%`), respaldo documental (`20%`), abstención (`20%`), latencia de inferencia en caliente (`15%`), consumo de recursos respecto a 8 GB de RAM (`10%`) y licencia (`5%`), en escala de `1` a `5` calculada en `src/analyze_and_plot.py`."""),

    ("code", """decision = pd.read_csv("results/decision_matrix.csv")
print(decision.to_string(index=False))"""),

    ("md", """### Modelo ganador y compromisos
- **Modelo elegido:** **`qwen2.5:3b`** (`3.943 / 5.0`, Ranking #1).
- **Por qué gana:** Duplica prácticamente el Exact Match de los otros dos candidatos (`0.65` vs `0.35` y `0.30`), logra `100%` de citas verificables en contexto, es el único modelo capaz de abstenerse (`25%`, sin falsos rechazos en preguntas respondibles) y cabe cómodamente en `1.9 GB` en disco (`Q4_K_M`) con latencia moderada (`4.29 s` p50 en CPU).
- **Compromisos y limitaciones:**
  1. **Abstención insuficiente (25%):** Para la Entrega Final con recuperación vectorial (`top-k` chunks con ruido real), habrá que reforzar el *prompt* (ej. *few-shot* de abstención o verificación en dos pasos) para elevar la detección de casos no respondibles sin disparar la sobre-abstención.
  2. **Latencia en CPU (~4.3 s de generación, ~6.3 s total en caliente):** Es ~4.9× más lento que `llama3.2:1b`, aunque su ventaja en precisión y obediencia de formato hace inviable usar el modelo 1B para un RAG confiable.
  3. **Licencia:** Usa *Qwen RESEARCH LICENSE AGREEMENT*; es apto para investigación y uso académico, aunque si se escalara a producto comercial requeriría revisar sus términos frente a alternativas Apache 2.0.
  4. **Siguiente paso hacia la Entrega Final:** Integrar *chunking*, *embeddings* y *vector store*, manteniendo `data/questions_test.json` reservado únicamente para la evaluación final."""),
]


def build() -> None:
    ns: dict = {}
    cells = []
    exec_idx = 1
    html_parts = [
        "<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'>",
        "<title>Informe de Avance RAG - Electivo Deep Learning</title>",
        "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:980px;margin:2rem auto;padding:0 1.2rem;line-height:1.55;color:#1f2937}"
        "h1,h2,h3{color:#111827;margin-top:1.8rem} table{border-collapse:collapse;width:100%;margin:1rem 0;font-size:.9rem}"
        "th,td{border:1px solid #d1d5db;padding:.45rem .6rem;text-align:left} th{background:#f3f4f6}"
        "pre{background:#f8fafc;border:1px solid #e5e7eb;padding:.8rem;overflow-x:auto;border-radius:6px;font-size:.85rem}"
        "blockquote{border-left:4px solid #3b82f6;background:#eff6ff;padding:.6rem 1rem;margin:1rem 0}"
        "img{max-width:100%;height:auto;border:1px solid #e5e7eb;border-radius:6px;margin:1rem 0}</style>",
        "</head><body>",
    ]

    try:
        from markdown_it import MarkdownIt
        md_render = MarkdownIt("commonmark").enable("table").render
    except Exception:
        md_render = lambda s: f"<pre>{html.escape(s)}</pre>"

    for kind, content in CELLS_SPEC:
        if kind == "md":
            cells.append(md_cell(content))
            html_parts.append(md_render(content))
        elif kind == "code":
            c = code_cell(content, ns, exec_idx)
            cells.append(c)
            exec_idx += 1
            html_parts.append(f"<pre><code>{html.escape(content)}</code></pre>")
            if c["outputs"]:
                out = "".join(c["outputs"][0]["text"])
                html_parts.append(f"<pre>{html.escape(out)}</pre>")
        elif kind == "img":
            c = img_cell(content, exec_idx)
            cells.append(c)
            exec_idx += 1
            b64 = base64.b64encode(content.read_bytes()).decode("ascii")
            html_parts.append(f"<img src='data:image/png;base64,{b64}' alt='{html.escape(content.name)}'/>")

    html_parts.append("</body></html>")

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": sys.version.split()[0]},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    HTML_PATH.write_text("\n".join(html_parts), encoding="utf-8")
    print(f"Generados {NB_PATH} ({len(cells)} celdas) y {HTML_PATH}")


if __name__ == "__main__":
    build()
