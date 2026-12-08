# Reporte del Corpus (`data/corpus.jsonl`)

## 1. Fuente y licencia
- **Conjunto de origen:** SQuAD 2.0 (`dev-v2.0.json`), versión en inglés.
- **URL oficial:** <https://rajpurkar.github.io/SQuAD-explorer/>
- **Fecha de acceso:** 2026-12-06
- **Licencia:** CC BY-SA 4.0 (verificada en el sitio oficial de SQuAD; ver instrucciones de descarga en `data/raw/README.md`).
- **Idioma:** Corpus, preguntas y prompt en inglés; documentación e informe en español.

## 2. Criterios de inclusión, exclusión y limpieza
Generado de forma reproducible mediante `src/build_corpus.py` con semilla fija `SEED = 42`:
- **Universo inicial (`dev-v2.0.json`):** 35 artículos, 1,204 párrafos.
- **Criterios de inclusión por párrafo:**
  1. Longitud entre **80 y 250 palabras** (evita fragmentos triviales y elimina riesgo de truncamiento con `num_ctx = 4096`).
  2. Al menos **3 preguntas respondibles** y **1 pregunta no respondible** asociadas en SQuAD 2.0.
  - Párrafos candidatos tras el filtro: **1,044** (35 títulos únicos, 1,044 hashes únicos).
- **Criterios de exclusión y deduplicación:**
  - Se barajan los candidatos con `SEED = 42` y se seleccionan los primeros **12 párrafos** (`DOC01`–`DOC12`) exigiendo **artículos distintos** (sin repetir `title`) y **hash SHA-256 único** sobre el texto normalizado (`strip().lower()` y espacios colapsados) para evitar duplicados.
  - Se aplica `strip()` sobre el texto; los caracteres de salto de línea internos propios del JSON original (p. ej. `CO\n2` en `DOC01`) se conservan para mantener fidelidad exacta con los índices de respuesta de SQuAD.

## 3. Composición de los 12 documentos (`DOC01`–`DOC12`)

| `doc_id` | Artículo (`title`) | Palabras | Preguntas tomadas |
|---|---|---:|---|
| `DOC01` | `Oxygen` | 103 | 3 respondibles + 1 no respondible |
| `DOC02` | `Black_Death` | 91 | 3 respondibles + 1 no respondible |
| `DOC03` | `Normans` | 119 | 3 respondibles + 1 no respondible |
| `DOC04` | `Scottish_Parliament` | 96 | 3 respondibles + 1 no respondible |
| `DOC05` | `Rhine` | 90 | 3 respondibles + 1 no respondible |
| `DOC06` | `Prime_number` | 115 | 3 respondibles + 1 no respondible |
| `DOC07` | `Packet_switching` | 111 | 3 respondibles + 1 no respondible |
| `DOC08` | `Jacksonville,_Florida` | 145 | 3 respondibles + 1 no respondible |
| `DOC09` | `Yuan_dynasty` | 108 | 2 respondibles |
| `DOC10` | `Geology` | 173 | 2 respondibles |
| `DOC11` | `Steam_engine` | 190 | 2 respondibles |
| `DOC12` | `Islamism` | 90 | 2 respondibles |

- **Rango de longitud:** 90 a 190 palabras (promedio: **119.25 palabras**).

## 4. Partición `dev` / `test` y prevención de fuga de datos
- Total muestreado: **40 preguntas** (**32 respondibles** + **8 no respondibles**).
- Se barajan por separado con `SEED = 42` y se reparten en:
  - `data/questions_dev.json`: **20 preguntas** (16 respondibles + 4 no respondibles, `DEV01`–`DEV20`), utilizadas en todo el experimento del Avance.
  - `data/questions_test.json`: **20 preguntas** (16 respondibles + 4 no respondibles, `TEST01`–`TEST20`), **congeladas y nunca cargadas** en `src/run_experiment.py` ni usadas para ajustar el prompt o seleccionar hiperparámetros.
- Todas las preguntas no respondibles cuentan con `absence_justification` redactada y revisada manualmente.
- **Declaración de posible contaminación:** SQuAD 2.0 es un dataset público previo a la fecha de entrenamiento de los modelos evaluados, por lo que pudo estar presente en su preentrenamiento; por ello la evaluación exige cita literal (`EVIDENCE`) y separa respuestas respaldadas por el contexto de uso de conocimiento previo.
