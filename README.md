# Avance RAG — Comparación de LLMs locales (Ollama + SQuAD 2.0)

Evaluación comparativa de tres modelos de lenguaje locales ejecutados mediante **Ollama** sobre un subconjunto curado de **SQuAD 2.0** (sin etapa de recuperación vectorial todavía; contexto = párrafo de oro) para seleccionar el modelo generador base de un pipeline RAG bajo restricciones de hardware (`8 GB RAM`, sin GPU dedicada).

## Objetivo
Comparar calidad extractiva (`EM`, `F1`), respaldo documental (`EVIDENCE` literal en contexto), capacidad de abstención ante preguntas no respondibles (`INSUFFICIENT_EVIDENCE`), latencia (separando carga inicial de inferencia en caliente) y huella de recursos entre **3 organizaciones y 3 tamaños distintos**:
- `llama3.2:1b` (Meta, 1.2B, Q8_0)
- `gemma3:4b` (Google, 3.9B, Q4_K_M)
- `qwen2.5:3b` (Alibaba Cloud, 3.1B, Q4_K_M)

## Estructura del repositorio
```text
├── config/
│   ├── models.yaml          # Ficha técnica y parámetros congelados de inferencia
│   ├── prompt_v1.txt        # System prompt congelado
│   └── prompt_v1.sha256     # Hash SHA-256 del prompt
├── data/
│   ├── raw/README.md        # URL, licencia (CC BY-SA 4.0) e instrucciones de descarga
│   ├── corpus.jsonl         # 12 contextos curados (DOC01..DOC12)
│   ├── corpus_report.md     # Criterios de inclusión, exclusión y limpieza
│   ├── questions_dev.json   # 20 preguntas dev (16 respondibles + 4 no respondibles)
│   └── questions_test.json  # 20 preguntas test (congeladas, NO usadas en el Avance)
├── results/
│   ├── env.json             # Hardware, SO, Python, Ollama y IDs de modelos
│   ├── runs_raw.jsonl       # 120 respuestas crudas + telemetría Ollama
│   ├── runs_raw.csv         # Versión CSV cruda
│   ├── runs.csv             # 120 filas evaluadas (EM, F1, cita, revisión manual)
│   ├── metrics_by_model.csv # Resumen agregado por modelo
│   ├── decision_matrix.csv  # Matriz de decisión ponderada
│   └── figures/*.png        # Gráficos comparativos
├── src/
│   ├── build_corpus.py      # Construcción reproducible del corpus y partición dev/test
│   ├── justify.py           # Asistente para justificar preguntas no respondibles
│   ├── smoke_test.py        # Prueba de humo inicial sobre Ollama
│   ├── run_experiment.py    # Ejecución 3 modelos x 20 preguntas dev x 2 corridas
│   ├── evaluate.py          # Cálculo de EM, F1, abstención, cita y revisión manual
│   ├── analyze_and_plot.py  # Generación de figuras y matriz de decisión
│   └── build_notebook.py    # Generación y ejecución de informe_avance.ipynb / .html
├── informe_avance.ipynb     # Informe técnico ejecutable
├── informe_avance.html      # Versión HTML exportada
└── requirements.txt         # Dependencias fijadas (Python 3.13.5)
```

## Requisitos e instalación
- **Python:** `3.13.5`
- **Ollama:** `0.40.21` (o compatible) ejecutándose localmente en `http://localhost:11434`.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Descargar los modelos en Ollama:
```powershell
ollama pull llama3.2:1b
ollama pull gemma3:4b
ollama pull qwen2.5:3b
```

## Cómo reproducir cada paso
1. **Descargar SQuAD 2.0** siguiendo [data/raw/README.md](data/raw/README.md) y guardar `dev-v2.0.json` en `data/dev-v2.0.json`.
2. **Construir corpus y preguntas (`SEED = 42`):**
   ```powershell
   python src/build_corpus.py
   ```
3. **Ejecutar experimento completo (3 × 20 × 2 = 120 llamadas, reanudable):**
   ```powershell
   python src/run_experiment.py
   ```
4. **Evaluar métricas y generar tablas:**
   ```powershell
   python src/evaluate.py
   ```
5. **Generar gráficos y matriz de decisión:**
   ```powershell
   python src/analyze_and_plot.py
   ```
6. **Regenerar y ejecutar el informe:**
   ```powershell
   python src/build_notebook.py
   ```

## Limitaciones declaradas
- En este Avance **no existe etapa de recuperación** (cada pregunta recibe su párrafo de oro); los fallos de retrieval no se miden aún.
- El corpus, preguntas y prompt están en **inglés** (SQuAD 2.0); el informe está en **español**.
- SQuAD 2.0 es un dataset público previo al corte de entrenamiento de los modelos, por lo que existe **posible contaminación por preentrenamiento**; se exige cita literal (`EVIDENCE`) para separar respaldo en contexto de conocimiento previo.
- `data/questions_test.json` permanece **congelado y sin uso** durante todo el Avance para evitar fuga de datos.
